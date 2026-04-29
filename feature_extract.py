from pathlib import Path

import json
import numpy as np


EPS = 1e-12


def db10(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


def db20(x):
    return 20.0 * np.log10(np.maximum(x, EPS))


def load_ir(path):
    x = np.load(path)
    return np.asarray(x, dtype=np.float32).reshape(-1)


def find_peak_index(ir, fs=None, search_ms=12.0):
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)

    if fs is None:
        return int(np.argmax(np.abs(ir)))

    n_search = min(len(ir), int(round(search_ms * 1e-3 * fs)))
    if n_search <= 0:
        return int(np.argmax(np.abs(ir)))

    return int(np.argmax(np.abs(ir[:n_search])))


def latency_ms_from_ir(ir, fs):
    idx = find_peak_index(ir, fs=fs, search_ms=12.0)
    return 1e3 * idx / fs


def window_around_peak(ir, fs, pre_ms=0.5, post_ms=8.0):
    """
    Extract an early-response window around the dominant IR peak.
    """
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)
    peak = find_peak_index(ir, fs=fs, search_ms=12.0)

    pre = int(round(pre_ms * 1e-3 * fs))
    post = int(round(post_ms * 1e-3 * fs))

    s = max(0, peak - pre)
    e = min(len(ir), peak + post)

    return ir[s:e].copy(), peak, s, e


def early_late_energy_ratio_db(ir, fs, split_ms=3.0, total_ms=20.0):
    """
    Ratio of late energy to early energy relative to the dominant peak.
    This is more honest than claiming direct distortion measurement.
    """
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)
    peak = find_peak_index(ir, fs=fs, search_ms=12.0)

    split = peak + int(round(split_ms * 1e-3 * fs))
    stop = peak + int(round(total_ms * 1e-3 * fs))

    split = min(max(split, 0), len(ir))
    stop = min(max(stop, split + 1), len(ir))

    early = ir[max(0, peak - int(round(0.5e-3 * fs))):split]
    late = ir[split:stop]

    e_early = np.sum(early ** 2) + EPS
    e_late = np.sum(late ** 2) + EPS

    val = db10(e_late / e_early)
    return float(np.clip(val, -80.0, 40.0))


def leakage_proxy_db(ir, fs, main_ms=1.5, total_ms=12.0):
    """
    Leakage/crosstalk proxy:
    compares energy near the main peak to the remaining early-response energy.

    This is NOT a true crosstalk measurement.
    It is a proxy for extra off-peak/leakage-like spread in the response.
    """
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)
    peak = find_peak_index(ir, fs=fs, search_ms=12.0)

    main_half = int(round((main_ms * 1e-3 * fs) / 2.0))
    total = int(round(total_ms * 1e-3 * fs))

    s_all = max(0, peak - main_half)
    e_all = min(len(ir), peak + total)

    s_main = max(0, peak - main_half)
    e_main = min(len(ir), peak + main_half)

    region = ir[s_all:e_all]
    main = ir[s_main:e_main]

    e_region = np.sum(region ** 2) + EPS
    e_main = np.sum(main ** 2) + EPS
    e_other = max(e_region - e_main, EPS)

    val = db10(e_other / e_main)
    return float(np.clip(val, -80.0, 20.0))


def compute_mag_spectrum_from_ir(ir, fs, nfft=8192):
    """
    Magnitude spectrum of an early IR window.
    Returns positive frequencies and magnitude in dB normalized at 1 kHz.
    """
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)

    if len(ir) < 8:
        f = np.linspace(0, fs / 2, num=nfft // 2 + 1)
        mag_db = np.full_like(f, -120.0, dtype=np.float32)
        return f, mag_db

    win = np.hanning(len(ir)).astype(np.float32)
    xw = ir * win

    X = np.fft.rfft(xw, n=nfft)
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mag = np.abs(X) + EPS
    mag_db = db20(mag)

    # normalize at 1 kHz for shape comparison
    ref_idx = int(np.argmin(np.abs(f - 1000.0)))
    mag_db = mag_db - mag_db[ref_idx]

    return f.astype(np.float32), mag_db.astype(np.float32)


def band_mean_db(f, mag_db, f_lo, f_hi):
    mask = (f >= f_lo) & (f < f_hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean(mag_db[mask]))


def fit_tilt_db_per_oct(f, mag_db, f_lo=100.0, f_hi=8000.0):
    """
    Fit magnitude(dB) versus log2(frequency), returning slope in dB/oct.
    """
    mask = (f >= f_lo) & (f <= f_hi)
    if np.sum(mask) < 2:
        return 0.0

    x = np.log2(f[mask] + EPS)
    y = mag_db[mask]

    x = x - np.mean(x)
    denom = np.sum(x ** 2) + EPS
    slope = np.sum(x * (y - np.mean(y))) / denom
    return float(slope)


def fr_variance_db(f, mag_db, f_lo=100.0, f_hi=8000.0):
    mask = (f >= f_lo) & (f <= f_hi)
    if not np.any(mask):
        return 0.0
    return float(np.var(mag_db[mask]))


def spectral_flatness_from_mag_db(f, mag_db, f_lo=100.0, f_hi=8000.0):
    """
    Flatness computed from linear magnitude reconstructed from dB spectrum.
    """
    mask = (f >= f_lo) & (f <= f_hi)
    if not np.any(mask):
        return 0.0

    mag_lin = 10.0 ** (mag_db[mask] / 20.0)
    gm = np.exp(np.mean(np.log(np.maximum(mag_lin, EPS))))
    am = np.mean(mag_lin) + EPS
    return float(gm / am)


def snr_proxy_db(ir, fs, signal_ms=8.0, noise_ms=15.0):
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)
    peak = find_peak_index(ir, fs=fs, search_ms=12.0)

    sig_stop = min(len(ir), peak + int(round(signal_ms * 1e-3 * fs)))
    noise_start = sig_stop
    noise_stop = min(len(ir), noise_start + int(round(noise_ms * 1e-3 * fs)))

    sig = ir[max(0, peak - int(round(0.5e-3 * fs))):sig_stop]
    noi = ir[noise_start:noise_stop]

    if len(sig) == 0:
        return 0.0
    if len(noi) == 0:
        return 60.0

    p_sig = np.mean(sig ** 2) + EPS
    p_noi = np.mean(noi ** 2) + EPS

    val = db10(p_sig / p_noi)
    return float(np.clip(val, -20.0, 60.0))

def channel_feature_block(ir, fs, prefix):
    """
    Build deterministic QC features for one channel IR.
    """
    ir = np.asarray(ir, dtype=np.float32).reshape(-1)

    lat_ms = latency_ms_from_ir(ir, fs)
    ir_early, _, _, _ = window_around_peak(ir, fs, pre_ms=0.5, post_ms=8.0)

    f, mag_db = compute_mag_spectrum_from_ir(ir_early, fs)

    feats = {
        f"{prefix}_latency_ms": float(lat_ms),

        # FR summaries
        f"{prefix}_bass_db": band_mean_db(f, mag_db, 20.0, 250.0),
        f"{prefix}_lowmid_db": band_mean_db(f, mag_db, 250.0, 1000.0),
        f"{prefix}_presence_db": band_mean_db(f, mag_db, 1000.0, 4000.0),
        f"{prefix}_treble_db": band_mean_db(f, mag_db, 4000.0, 8000.0),

        # Shape summaries
        f"{prefix}_tilt_db_per_oct": fit_tilt_db_per_oct(f, mag_db),
        f"{prefix}_fr_var_db": fr_variance_db(f, mag_db),
        f"{prefix}_flatness": spectral_flatness_from_mag_db(f, mag_db),

        # Honest proxy metrics
        f"{prefix}_leakage_proxy_db": leakage_proxy_db(ir, fs),
        f"{prefix}_late_energy_ratio_db": early_late_energy_ratio_db(ir, fs),
        f"{prefix}_snr_proxy_db": snr_proxy_db(ir, fs),
    }

    return feats


def combine_lr_features(feats_L, feats_R):
    out = {}
    out.update(feats_L)
    out.update(feats_R)

    # Existing mismatch features
    out["delay_mismatch_ms"] = abs(out["L_latency_ms"] - out["R_latency_ms"])
    out["tilt_diff_db_per_oct"] = abs(out["L_tilt_db_per_oct"] - out["R_tilt_db_per_oct"])

    out["bass_mismatch_db"] = abs(out["L_bass_db"] - out["R_bass_db"])
    out["lowmid_mismatch_db"] = abs(out["L_lowmid_db"] - out["R_lowmid_db"])
    out["presence_mismatch_db"] = abs(out["L_presence_db"] - out["R_presence_db"])
    out["treble_mismatch_db"] = abs(out["L_treble_db"] - out["R_treble_db"])

    out["fr_var_max_db"] = max(out["L_fr_var_db"], out["R_fr_var_db"])
    out["leakage_proxy_max_db"] = max(out["L_leakage_proxy_db"], out["R_leakage_proxy_db"])
    out["late_energy_ratio_max_db"] = max(out["L_late_energy_ratio_db"], out["R_late_energy_ratio_db"])
    out["snr_proxy_min_db"] = min(out["L_snr_proxy_db"], out["R_snr_proxy_db"])

    # NEW signed asymmetry features
    out["latency_diff_signed_ms"] = out["L_latency_ms"] - out["R_latency_ms"]
    out["tilt_diff_signed_db_per_oct"] = out["L_tilt_db_per_oct"] - out["R_tilt_db_per_oct"]

    out["bass_diff_signed_db"] = out["L_bass_db"] - out["R_bass_db"]
    out["lowmid_diff_signed_db"] = out["L_lowmid_db"] - out["R_lowmid_db"]
    out["presence_diff_signed_db"] = out["L_presence_db"] - out["R_presence_db"]
    out["treble_diff_signed_db"] = out["L_treble_db"] - out["R_treble_db"]

    out["fr_var_diff_signed_db"] = out["L_fr_var_db"] - out["R_fr_var_db"]
    out["flatness_diff_signed"] = out["L_flatness"] - out["R_flatness"]
    out["snr_diff_signed_db"] = out["L_snr_proxy_db"] - out["R_snr_proxy_db"]
    out["leakage_diff_signed_db"] = out["L_leakage_proxy_db"] - out["R_leakage_proxy_db"]
    out["late_energy_diff_signed_db"] = out["L_late_energy_ratio_db"] - out["R_late_energy_ratio_db"]

    # NEW aggregate imbalance features
    out["spectral_mismatch_sum_db"] = (
        out["bass_mismatch_db"]
        + out["lowmid_mismatch_db"]
        + out["presence_mismatch_db"]
        + out["treble_mismatch_db"]
    )

    out["spectral_mismatch_max_db"] = max(
        out["bass_mismatch_db"],
        out["lowmid_mismatch_db"],
        out["presence_mismatch_db"],
        out["treble_mismatch_db"],
    )

    out["channel_quality_gap_db"] = (
        max(out["L_fr_var_db"], out["R_fr_var_db"])
        - min(out["L_snr_proxy_db"], out["R_snr_proxy_db"])
    )

    return out


def extract_features(ir_L, ir_R, fs=48000):
    """
    Main feature entrypoint for downstream guardrails / ML.
    """
    feats_L = channel_feature_block(ir_L, fs, prefix="L")
    feats_R = channel_feature_block(ir_R, fs, prefix="R")
    feats = combine_lr_features(feats_L, feats_R)
    for k, v in feats.items():
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            feats[k] = 0.0
    return feats


def save_features_json(features, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(features, f, indent=2)


def save_features_npz(features, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(path, **{k: np.array(v, dtype=np.float32) for k, v in features.items()})


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"

    fs = 48000
    ir_L = load_ir(out_dir / "IR_clean_L.npy")
    ir_R = load_ir(out_dir / "IR_clean_R.npy")

    feats = extract_features(ir_L, ir_R, fs=fs)

    save_features_json(feats, out_dir / "features_step4.json")
    save_features_npz(feats, out_dir / "features_step4.npz")

    print("Saved:")
    print("  out/features_step4.json")
    print("  out/features_step4.npz")


if __name__ == "__main__":
    main()