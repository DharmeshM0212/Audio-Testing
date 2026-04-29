import numpy as np
from scipy.signal import stft, istft

def gcc_phat_tdoa(x0, x1, fs, nfft=2048):
    # GCC-PHAT for TDOA between two mic signals
    X0 = np.fft.rfft(x0, nfft)
    X1 = np.fft.rfft(x1, nfft)
    R = X0 * np.conj(X1)
    R /= np.maximum(np.abs(R), 1e-12)
    r = np.fft.irfft(R, nfft)
    # shift so zero lag is at center
    r = np.concatenate((r[-(nfft//2):], r[:(nfft//2)]))
    idx = np.argmax(np.abs(r))
    lag = idx - (nfft//2)
    tau = lag / fs
    return tau

def mvdr_two_mic(X, Rnn, tau, fs):
    """
    MVDR per frequency bin for 2 mics.
    X: (2, F, T) STFT of two channels
    Rnn: (F, 2, 2) noise covariance per bin
    tau: target TDOA (seconds)
    """
    F, T = X.shape[1], X.shape[2]
    freqs = np.linspace(0, fs/2, F)
    Y = np.zeros((F, T), dtype=np.complex64)
    eye = np.eye(2)
    for fbin in range(F):
        a = np.array([1.0, np.exp(-1j*2*np.pi*freqs[fbin]*tau)], dtype=np.complex64)  # steering
        R = Rnn[fbin] + 1e-6 * eye
        Rinv = np.linalg.inv(R)
        denom = np.conj(a).T @ Rinv @ a
        w = (Rinv @ a) / np.maximum(denom, 1e-12)
        # apply weights to two-mic STFT at this bin
        Y[fbin, :] = w.conj().T @ X[:, fbin, :]
    return Y

def estimate_noise_cov(X_noise):
    """
    X_noise: (2, F, Tn) STFT of noise-only segment
    Returns Rnn: (F, 2, 2)
    """
    _, F, Tn = X_noise.shape
    Rnn = np.zeros((F, 2, 2), dtype=np.complex64)
    for f in range(F):
        Xi = X_noise[:, f, :]  # (2, Tn)
        Rnn[f] = (Xi @ Xi.conj().T) / max(Tn, 1)
    return Rnn

def wiener_filter(Y, Y_noise, floor=0.05):
    """
    Y: (F, T) complex STFT of beamformed signal
    Y_noise: (F, Tn) complex STFT of noise-only segment (post-beamforming)
    """
    Py = np.mean(np.abs(Y)**2, axis=1, keepdims=True)  # (F,1)
    Pn = np.mean(np.abs(Y_noise)**2, axis=1, keepdims=True) + 1e-12
    G = np.clip((Py - Pn) / np.maximum(Py, 1e-12), floor, 1.0)  # Wiener gain
    return G * Y