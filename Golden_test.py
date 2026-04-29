import numpy as np
import soundfile as sf
from pathlib import Path

def generate_log_sine_sweep(fs=48000, dur_s=4.0, f_start=20.0, f_end=20000.0):
    """
    Exponential (log) sine sweep per Farina. Returns sweep and its inverse filter.
    """
    N = int(dur_s * fs)
    t = np.arange(N) / fs
    # Exponential sweep law
    K = dur_s / np.log(f_end / f_start)
    w1 = 2 * np.pi * f_start
    sweep = np.sin(w1 * K * (np.exp(t / K) - 1.0)).astype(np.float32)

    # Inverse filter (time-reversed sweep with amplitude correction)
    # Amplitude correction factor per instantaneous frequency
    # See Farina 2000 for derivation; simplified practical version:
    inst_freq = f_start * np.exp(t / K)
    amp_corr = inst_freq  # proportional to frequency
    inv = sweep[::-1] / np.maximum(amp_corr[::-1], 1e-6)
    inv = (inv / np.max(np.abs(inv)+1e-12)).astype(np.float32)
    sweep = (sweep / np.max(np.abs(sweep)+1e-12)).astype(np.float32)
    return sweep, inv

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    (root / "HEAD-TEST"/ "signals").mkdir(parents=True, exist_ok=True)
    fs = 48000
    sweep, inv = generate_log_sine_sweep(fs=fs, dur_s=4.0, f_start=20, f_end=20000)
    sf.write(str(root / "HEAD-TEST"/ "signals" / "ess_48k.wav"), sweep, fs)
    sf.write(str(root / "HEAD-TEST"/ "signals" / "ess_inv_48k.wav"), inv, fs)
    print("Saved: signals/ess_48k.wav and signals/ess_inv_48k.wav")

    