import numpy as np
import soundfile as sf
import pyroomacoustics as pra
from pathlib import Path
from scipy.signal import lfilter, butter


EPS = 1e-12


def db(val):
    return 20.0 * np.log10(np.maximum(val, EPS))


def _safe_peak_normalize(x, peak_target=0.99):
    peak = np.max(np.abs(x)) + EPS
    if peak > peak_target:
        x = x * (peak_target / peak)
    return x.astype(np.float32)


def tilt_filter(x, fs, tilt_db_per_oct=0.0):
    """
    Simple approximate spectral tilt.
    Positive tilt_db_per_oct -> brighter
    Negative tilt_db_per_oct -> darker

    Implemented with a lowpass split:
        out = g_low * low + g_high * (x - low)

    This is not a true shelf-per-octave design, but is adequate for
    simulation-backed defect generation.
    """
    x = np.asarray(x, dtype=np.float32)

    if abs(tilt_db_per_oct) < 1e-9:
        return x.copy()

    f0 = 300.0
    w0 = f0 / (fs / 2.0)
    gain_db = np.clip(2.0 * tilt_db_per_oct, -12.0, 12.0)

    b, a = butter(2, w0, btype="low", analog=False)
    low = lfilter(b, a, x).astype(np.float32)
    high = x - low

    g_low = 10.0 ** (gain_db / 20.0)
    g_high = 10.0 ** (-gain_db / 20.0)

    out = g_low * low + g_high * high
    return out.astype(np.float32)


def add_harmonic_distortion(x, k=0.0):
    """
    Soft cubic nonlinearity to simulate driver distortion.
    k ~ 0.0 to 0.2 is a reasonable rough simulation range.
    """
    x = np.asarray(x, dtype=np.float32)

    if k <= 0.0:
        return x.copy()

    y = x + k * (x ** 3)
    return y.astype(np.float32)


def apply_integer_delay(sig, fs, delay_ms):
    """
    Integer-sample delay/advance for simulation simplicity.
    Positive delay_ms delays the signal.
    Negative delay_ms advances it.
    """
    sig = np.asarray(sig, dtype=np.float32)

    if abs(delay_ms) < 1e-9:
        return sig.copy()

    n = int(round(delay_ms * 1e-3 * fs))
    N = len(sig)

    if n > 0:
        out = np.concatenate([np.zeros(n, dtype=np.float32), sig])[:N]
    elif n < 0:
        shift = -n
        out = np.pad(sig[shift:], (0, min(shift, N)), mode="constant")[:N]
    else:
        out = sig.copy()

    return out.astype(np.float32)


def add_crosstalk(sL, sR, crosstalk_db):
    """
    Symmetric linear electrical/acoustic leakage model.

    If crosstalk_db = -35 dB, each channel gets a small scaled copy of the
    opposite channel.

    IMPORTANT:
    Mixing uses the ORIGINAL channels, not sequentially updated ones.
    """
    sL = np.asarray(sL, dtype=np.float32)
    sR = np.asarray(sR, dtype=np.float32)

    if not np.isfinite(crosstalk_db):
        return sL.copy(), sR.copy()

    xt_gain = 10.0 ** (crosstalk_db / 20.0)

    sL0 = sL.copy()
    sR0 = sR.copy()

    mixed_L = sL0 + xt_gain * sR0
    mixed_R = sR0 + xt_gain * sL0

    return mixed_L.astype(np.float32), mixed_R.astype(np.float32)


def add_background_noise(rec, bg_noise_db, rng):
    """
    Add per-mic white Gaussian noise at a target RMS relative to each mic signal.

    bg_noise_db is interpreted as:
        noise_rms = signal_rms * 10^(bg_noise_db / 20)

    So -25 dB means noise RMS is 25 dB below signal RMS.
    """
    rec = np.asarray(rec, dtype=np.float32)

    if bg_noise_db is None:
        return rec.copy()

    noise = rng.standard_normal(rec.shape, dtype=np.float32)

    sig_rms = np.sqrt(np.mean(rec ** 2, axis=1, keepdims=True) + EPS)
    noise_rms = np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True) + EPS)
    target_noise_rms = sig_rms * (10.0 ** (bg_noise_db / 20.0))

    noise = noise * (target_noise_rms / (noise_rms + EPS))
    return (rec + noise).astype(np.float32)


def simulate_playback(
    record_len,
    fs,
    sweep_L,
    sweep_R,
    room_dim=(3.0, 3.0, 2.5),
    absorption=0.4,
    max_order=8,
    head_center=(1.5, 1.5, 1.4),
    ear_offset=0.08,
    driver_offset=0.03,
    bg_noise_db=-25,
    defects=None,
    seed=1234,
):
    """
    Simulate L/R drivers playing sweeps into two measurement mics near the ears.

    Supported defects:
        delay_ms_L, delay_ms_R
        tilt_db_per_oct_L, tilt_db_per_oct_R
        distortion_k_L, distortion_k_R
        crosstalk_db
        swap_channels

    Returns:
        out : np.ndarray, shape (2, record_len), float32
            Simulated two-mic recording [mic_L, mic_R]
    """
    if defects is None:
        defects = {}

    rng = np.random.default_rng(seed)

    # Build room
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        absorption=absorption,
        max_order=max_order,
    )

    cx, cy, cz = head_center
    mic_L = np.array([cx - ear_offset, cy, cz], dtype=np.float64)
    mic_R = np.array([cx + ear_offset, cy, cz], dtype=np.float64)

    drv_L = mic_L - np.array([driver_offset, 0.0, 0.0], dtype=np.float64)
    drv_R = mic_R + np.array([driver_offset, 0.0, 0.0], dtype=np.float64)

    mics = np.vstack([mic_L, mic_R]).T
    room.add_microphone_array(pra.MicrophoneArray(mics, fs=fs))

    d = defects
    sL = np.asarray(sweep_L, dtype=np.float32).copy()
    sR = np.asarray(sweep_R, dtype=np.float32).copy()

    if d.get("swap_channels", False):
        sL, sR = sR.copy(), sL.copy()

    # Apply independent channel defects
    sL = apply_integer_delay(sL, fs, d.get("delay_ms_L", 0.0))
    sR = apply_integer_delay(sR, fs, d.get("delay_ms_R", 0.0))

    sL = tilt_filter(sL, fs, d.get("tilt_db_per_oct_L", 0.0))
    sR = tilt_filter(sR, fs, d.get("tilt_db_per_oct_R", 0.0))

    sL = add_harmonic_distortion(sL, d.get("distortion_k_L", 0.0))
    sR = add_harmonic_distortion(sR, d.get("distortion_k_R", 0.0))

    # Symmetric crosstalk mixing from original pre-mixed channels
    sL, sR = add_crosstalk(sL, sR, d.get("crosstalk_db", -np.inf))

    # Keep source signals numerically safe without destroying relative structure
    pair_peak = max(np.max(np.abs(sL)), np.max(np.abs(sR)), 1.0)
    if pair_peak > 0.99:
        scale = 0.99 / pair_peak
        sL = sL * scale
        sR = sR * scale

    room.add_source(drv_L, signal=sL)
    room.add_source(drv_R, signal=sR)

    room.simulate()
    rec = room.mic_array.signals.astype(np.float32)  # shape (2, N_sim)

    rec = add_background_noise(rec, bg_noise_db, rng)

    # Trim or zero-pad to requested record length
    out = np.zeros((2, record_len), dtype=np.float32)
    for m in range(2):
        r = rec[m]
        n_copy = min(len(r), record_len)
        out[m, :n_copy] = r[:n_copy]

    return _safe_peak_normalize(out, peak_target=0.99)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"
    signals_dir = project_dir / "signals"

    out_dir.mkdir(parents=True, exist_ok=True)

    fs = 48000
    sweep, sr = sf.read(signals_dir / "ess_48k.wav", dtype="float32")
    if sr != fs:
        raise ValueError(f"Expected {fs} Hz sweep, got {sr} Hz")

    defects = {
        "delay_ms_R": 15.0,
        "tilt_db_per_oct_R": -2.0,
        "crosstalk_db": -35.0,
        "distortion_k_R": 0.05,
    }

    rec = simulate_playback(
        record_len=len(sweep) + int(0.5 * fs),
        fs=fs,
        sweep_L=sweep,
        sweep_R=sweep,
        absorption=0.5,
        max_order=6,
        bg_noise_db=-25,
        defects=defects,
        seed=1234,
    )

    sf.write(out_dir / "mic_L.wav", rec[0], fs)
    sf.write(out_dir / "mic_R.wav", rec[1], fs)
    print("Saved: out/mic_L.wav, out/mic_R.wav")