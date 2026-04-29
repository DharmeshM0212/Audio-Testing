from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft

from Deconvolve import extract_segments, deconvolve_and_trim
from beamforming_ns import gcc_phat_tdoa, estimate_noise_cov, mvdr_two_mic, wiener_filter


EPS = 1e-12


def safe_normalize_audio(x, peak_target=0.99):
    x = np.asarray(x, dtype=np.float32)
    peak = np.max(np.abs(x)) + EPS
    if peak > peak_target:
        x = x * (peak_target / peak)
    return x.astype(np.float32)


def stft_1d(x, fs, nperseg=1024, noverlap=768):
    f, t, Z = stft(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    return f, t, Z


def istft_1d(Z, fs, nperseg=1024, noverlap=768):
    _, x = istft(
        Z,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        input_onesided=True,
        boundary=None,
    )
    return x.astype(np.float32)


def match_length(x, target_len):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    out = np.zeros(target_len, dtype=np.float32)
    n = min(len(x), target_len)
    out[:n] = x[:n]
    return out


def stack_two_mic_stft(z0, z1):
    """
    Convert two single-channel STFTs (F,T) into shape (2,F,T)
    expected by beamforming_ns.py
    """
    return np.stack([z0, z1], axis=0).astype(np.complex64)


def process_segment_pair(segL, segR, noiseL, noiseR, fs):
    """
    Process one sweep segment using the two mic recordings plus a gap/noise segment.

    Steps:
      1) STFT of the two mic sweep segments
      2) GCC-PHAT TDOA estimate
      3) STFT of the two mic noise gap segments
      4) estimate noise covariance from noise-only STFT
      5) MVDR beamforming
      6) Wiener filtering using beamformed noise
      7) ISTFT back to waveform
    """
    segL = np.asarray(segL, dtype=np.float32)
    segR = np.asarray(segR, dtype=np.float32)
    noiseL = np.asarray(noiseL, dtype=np.float32)
    noiseR = np.asarray(noiseR, dtype=np.float32)

    min_len = min(len(segL), len(segR))
    segL = segL[:min_len]
    segR = segR[:min_len]

    _, _, ZL = stft_1d(segL, fs)
    _, _, ZR = stft_1d(segR, fs)
    X = stack_two_mic_stft(ZL, ZR)  # (2,F,T)

    tau = gcc_phat_tdoa(segL, segR, fs)

    _, _, ZNL = stft_1d(noiseL, fs)
    _, _, ZNR = stft_1d(noiseR, fs)
    X_noise = stack_two_mic_stft(ZNL, ZNR)  # (2,F,Tn)

    Rnn = estimate_noise_cov(X_noise)

    Y_mvdr = mvdr_two_mic(X, Rnn, tau, fs)

    # Beamform the noise segment too, so Wiener filter has a post-beamforming noise reference
    Y_noise = mvdr_two_mic(X_noise, Rnn, tau, fs)

    Y = wiener_filter(Y_mvdr, Y_noise)

    y = istft_1d(Y, fs)
    y = match_length(y, min_len)

    return y.astype(np.float32), tau


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"
    signals_dir = project_dir / "signals"

    out_dir.mkdir(parents=True, exist_ok=True)

    fs = 48000
    gap_sec = 0.20
    pad_sec = 0.03

    seq_mic_L, sr1 = sf.read(out_dir / "seq_mic_L.wav", dtype="float32")
    seq_mic_R, sr2 = sf.read(out_dir / "seq_mic_R.wav", dtype="float32")
    inv_sweep, sr3 = sf.read(signals_dir / "ess_inv_48k.wav", dtype="float32")
    sweep, sr4 = sf.read(signals_dir / "ess_48k.wav", dtype="float32")

    if not (sr1 == sr2 == sr3 == sr4 == fs):
        raise ValueError(f"Sample-rate mismatch: got {sr1}, {sr2}, {sr3}, {sr4}, expected {fs}")

    segsL = extract_segments(seq_mic_L, fs, len(sweep), gap_sec=gap_sec, pad_sec=pad_sec)
    segsR = extract_segments(seq_mic_R, fs, len(sweep), gap_sec=gap_sec, pad_sec=pad_sec)

    # Use the gap as explicit noise-only reference for both sweep regions
    gapL = segsL["GAP"]
    gapR = segsR["GAP"]

    left_clean, tau_left = process_segment_pair(segsL["L"], segsR["L"], gapL, gapR, fs)
    right_clean, tau_right = process_segment_pair(segsL["R"], segsR["R"], gapL, gapR, fs)

    # Save cleaned waveform segments for debugging/traceability
    sf.write(out_dir / "clean_L.wav", safe_normalize_audio(left_clean), fs)
    sf.write(out_dir / "clean_R.wav", safe_normalize_audio(right_clean), fs)

    # Deconvolve cleaned segments and keep early IR windows
    keep_sec = 0.08

    ir_clean_L = deconvolve_and_trim(
        left_clean,
        inv_sweep,
        keep_sec=keep_sec,
        fs=fs,
        offset_sec=0.0,
        remove_dc=True,
        normalize=False,
    )

    ir_clean_R = deconvolve_and_trim(
        right_clean,
        inv_sweep,
        keep_sec=keep_sec,
        fs=fs,
        offset_sec=0.0,
        remove_dc=True,
        normalize=False,
    )

    np.save(out_dir / "IR_clean_L.npy", ir_clean_L.astype(np.float32))
    np.save(out_dir / "IR_clean_R.npy", ir_clean_R.astype(np.float32))

    # Diagnostic plot: raw deconvolution vs cleaned deconvolution on the left sweep
    raw_ir_left = deconvolve_and_trim(
        segsL["L"],
        inv_sweep,
        keep_sec=keep_sec,
        fs=fs,
        offset_sec=0.0,
        remove_dc=True,
        normalize=True,   # plot only
    )

    clean_ir_left_dbg = ir_clean_L.copy()
    dbg_peak = np.max(np.abs(clean_ir_left_dbg)) + EPS
    clean_ir_left_dbg = clean_ir_left_dbg / dbg_peak

    n_plot = min(len(raw_ir_left), len(clean_ir_left_dbg), int(0.02 * fs))
    t_ms = 1e3 * np.arange(n_plot) / fs

    plt.figure(figsize=(8, 4))
    plt.plot(t_ms, raw_ir_left[:n_plot], label="Raw deconvolved", linewidth=1.2)
    plt.plot(t_ms, clean_ir_left_dbg[:n_plot], label="Beamformed + Wiener + deconvolved", linewidth=1.2)
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude (normalized for plot)")
    plt.title("IR diagnostic: raw vs cleaned")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "ir_raw_vs_clean.png", dpi=150)
    plt.close()

    print("Saved:")
    print("  out/clean_L.wav")
    print("  out/clean_R.wav")
    print("  out/IR_clean_L.npy")
    print("  out/IR_clean_R.npy")
    print("  out/ir_raw_vs_clean.png")
    print(f"TDOA estimates: left={tau_left * 1e6:.2f} us, right={tau_right * 1e6:.2f} us")


if __name__ == "__main__":
    main()