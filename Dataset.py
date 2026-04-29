import numpy as np
from pathlib import Path
from joblib import dump
import soundfile as sf

try:
    from tqdm import trange
except Exception:
    def trange(n):
        return range(n)

from scipy.signal import stft, istft

from Deconvolve import extract_segments, deconvolve_and_trim
from Simulation import simulate_playback
from beamforming_ns import gcc_phat_tdoa, estimate_noise_cov, mvdr_two_mic, wiener_filter
from feature_extract import extract_features


FS = 48000

SIMPLE_DEFECT_CLASSES = ["DELAY", "EQ_TILT", "XTALK"]
ALL_DEFECT_CLASSES = ["DELAY", "EQ_TILT", "XTALK", "MULTI_DEFECT"]

N_PASS = 420
N_PER_SIMPLE_DEFECT = 150
N_MULTI_DEFECT = 120

NEAR_SPEC_RATIO_PASS = 0.10
NEAR_SPEC_RATIO_SIMPLE = 0.20
NEAR_SPEC_RATIO_MULTI = 0.15

BG_NOISE_RANGE_DB = (-26.0, -18.0)
ROOM_ABS_RANGE = (0.40, 0.62)
MAX_ORDER_RANGE = (4, 8)
RNG_SEED = 4242

EPS = 1e-12


def safe_float(x):
    x = float(x)
    if not np.isfinite(x):
        return 0.0
    return x


def stft_1d(x, fs, nperseg=1024, noverlap=768):
    _, _, Z = stft(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    return Z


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
    return np.stack([z0, z1], axis=0).astype(np.complex64)


def process_segment_pair(segL, segR, noiseL, noiseR, fs):
    segL = np.asarray(segL, dtype=np.float32)
    segR = np.asarray(segR, dtype=np.float32)
    noiseL = np.asarray(noiseL, dtype=np.float32)
    noiseR = np.asarray(noiseR, dtype=np.float32)

    min_len = min(len(segL), len(segR))
    segL = segL[:min_len]
    segR = segR[:min_len]

    ZL = stft_1d(segL, fs)
    ZR = stft_1d(segR, fs)
    X = stack_two_mic_stft(ZL, ZR)

    tau = gcc_phat_tdoa(segL, segR, fs)

    ZNL = stft_1d(noiseL, fs)
    ZNR = stft_1d(noiseR, fs)
    X_noise = stack_two_mic_stft(ZNL, ZNR)

    Rnn = estimate_noise_cov(X_noise)

    Y = mvdr_two_mic(X, Rnn, tau, fs)
    Y_noise = mvdr_two_mic(X_noise, Rnn, tau, fs)
    Y_ns = wiener_filter(Y, Y_noise)

    y = istft_1d(Y_ns, fs)
    y = match_length(y, min_len)

    return y.astype(np.float32), tau


def sequential_tracks(sweep, fs, gap_sec=0.20):
    N = len(sweep)
    gap = int(round(gap_sec * fs))

    L_track = np.concatenate([
        sweep.astype(np.float32),
        np.zeros(gap, dtype=np.float32),
        np.zeros(N, dtype=np.float32),
    ])
    R_track = np.concatenate([
        np.zeros(N, dtype=np.float32),
        np.zeros(gap, dtype=np.float32),
        sweep.astype(np.float32),
    ])
    return L_track, R_track


def sample_pass_case(rng, near_spec):
    d = {}

    if near_spec:
        delay = rng.uniform(0.25, 0.70)
        tilt = rng.choice([-1, 1]) * rng.uniform(0.8, 2.0)
        xtalk = rng.uniform(-34.0, -28.0)
        distortion = rng.uniform(0.00, 0.03)
    else:
        delay = rng.uniform(0.00, 0.20)
        tilt = rng.choice([-1, 1]) * rng.uniform(0.0, 0.8)
        xtalk = rng.uniform(-42.0, -34.0)
        distortion = rng.uniform(0.00, 0.02)

    if rng.random() < 0.5:
        d["delay_ms_L"] = float(delay)
    else:
        d["delay_ms_R"] = float(delay)

    if rng.random() < 0.5:
        d["tilt_db_per_oct_L"] = float(tilt)
    else:
        d["tilt_db_per_oct_R"] = float(tilt)

    d["crosstalk_db"] = float(xtalk)
    d["distortion_k_R"] = float(distortion)

    return d, {
        "binary": "PASS",
        "subtype": "PASS",
        "triage_subtype": "PASS",
        "delay_ms": 0.0,
        "tilt_db_per_oct": 0.0,
        "xtalk_db": -40.0,
    }


def sample_simple_defect_case(rng, cls, near_spec):
    d = {}
    sev = {"delay_ms": 0.0, "tilt_db_per_oct": 0.0, "xtalk_db": -40.0}

    if cls == "DELAY":
        val = rng.uniform(1.0, 1.4) if near_spec else rng.uniform(1.8, 8.0)
        sev["delay_ms"] = float(val)

        if rng.random() < 0.5:
            d["delay_ms_L"] = sev["delay_ms"]
        else:
            d["delay_ms_R"] = sev["delay_ms"]

        d["crosstalk_db"] = float(rng.uniform(-40.0, -30.0))
        d["distortion_k_R"] = float(rng.uniform(0.00, 0.03))

    elif cls == "EQ_TILT":
        val = rng.choice([-1, 1]) * (rng.uniform(3.0, 3.4) if near_spec else rng.uniform(4.0, 6.5))
        sev["tilt_db_per_oct"] = float(val)

        if rng.random() < 0.5:
            d["tilt_db_per_oct_L"] = sev["tilt_db_per_oct"]
        else:
            d["tilt_db_per_oct_R"] = sev["tilt_db_per_oct"]

        d["crosstalk_db"] = float(rng.uniform(-40.0, -30.0))
        d["distortion_k_R"] = float(rng.uniform(0.00, 0.03))

    elif cls == "XTALK":
        val = rng.uniform(-26.0, -24.5) if near_spec else rng.uniform(-22.0, -14.0)
        sev["xtalk_db"] = float(val)
        d["crosstalk_db"] = sev["xtalk_db"]

        if rng.random() < 0.5:
            d["delay_ms_L"] = float(rng.uniform(0.0, 0.15))
        else:
            d["delay_ms_R"] = float(rng.uniform(0.0, 0.15))

        if rng.random() < 0.5:
            d["tilt_db_per_oct_L"] = float(rng.choice([-1, 1]) * rng.uniform(0.0, 0.5))
        else:
            d["tilt_db_per_oct_R"] = float(rng.choice([-1, 1]) * rng.uniform(0.0, 0.5))

        d["distortion_k_R"] = float(rng.uniform(0.00, 0.02))

    else:
        raise ValueError(f"Unknown simple defect class: {cls}")

    if rng.random() < 0.03:
        d["swap_channels"] = True

    return d, {
        "binary": "DEFECT",
        "subtype": cls,
        "triage_subtype": cls,
        "delay_ms": sev["delay_ms"],
        "tilt_db_per_oct": sev["tilt_db_per_oct"],
        "xtalk_db": sev["xtalk_db"],
    }


def sample_multi_defect_case(rng, near_spec):
    d = {}
    delay_ms = float(rng.uniform(1.0, 1.4) if near_spec else rng.uniform(1.8, 5.5))
    tilt_db = float(rng.choice([-1, 1]) * (rng.uniform(3.0, 3.4) if near_spec else rng.uniform(4.0, 6.0)))
    xtalk_db = float(rng.uniform(-26.0, -24.5) if near_spec else rng.uniform(-22.0, -18.0))

    if rng.random() < 0.5:
        d["delay_ms_L"] = delay_ms
    else:
        d["delay_ms_R"] = delay_ms

    if rng.random() < 0.5:
        d["tilt_db_per_oct_L"] = tilt_db
    else:
        d["tilt_db_per_oct_R"] = tilt_db

    d["crosstalk_db"] = xtalk_db
    d["distortion_k_R"] = float(rng.uniform(0.03, 0.08))

    if rng.random() < 0.05:
        d["swap_channels"] = True

    return d, {
        "binary": "DEFECT",
        "subtype": "MULTI_DEFECT",
        "triage_subtype": "COMPLEX",
        "delay_ms": delay_ms,
        "tilt_db_per_oct": tilt_db,
        "xtalk_db": xtalk_db,
    }


def compute_case_features(rec, inv_sweep, sweep_len, fs, gap_sec=0.20, pad_sec=0.03):
    micL = np.asarray(rec[0], dtype=np.float32)
    micR = np.asarray(rec[1], dtype=np.float32)

    segsL = extract_segments(micL, fs, sweep_len, gap_sec=gap_sec, pad_sec=pad_sec)
    segsR = extract_segments(micR, fs, sweep_len, gap_sec=gap_sec, pad_sec=pad_sec)

    gapL = segsL["GAP"]
    gapR = segsR["GAP"]

    left_clean, _ = process_segment_pair(segsL["L"], segsR["L"], gapL, gapR, fs)
    right_clean, _ = process_segment_pair(segsL["R"], segsR["R"], gapL, gapR, fs)

    keep_sec = 0.08
    ir_clean_L = deconvolve_and_trim(left_clean, inv_sweep, keep_sec=keep_sec, fs=fs, offset_sec=0.0, remove_dc=True, normalize=False)
    ir_clean_R = deconvolve_and_trim(right_clean, inv_sweep, keep_sec=keep_sec, fs=fs, offset_sec=0.0, remove_dc=True, normalize=False)

    feats = extract_features(ir_clean_L, ir_clean_R, fs=fs)
    for k, v in feats.items():
        feats[k] = safe_float(v)
    return feats


def add_sample(rows_X, rows_bin, rows_sub, rows_tri, rows_sev, feat_names, feats, labels):
    if feat_names is None:
        feat_names = list(feats.keys())

    rows_X.append([safe_float(feats[k]) for k in feat_names])
    rows_bin.append(labels["binary"])
    rows_sub.append(labels["subtype"])
    rows_tri.append(labels["triage_subtype"])
    rows_sev.append([
        safe_float(labels["delay_ms"]),
        safe_float(labels["tilt_db_per_oct"]),
        safe_float(labels["xtalk_db"]),
    ])
    return feat_names


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"
    signals_dir = project_dir / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep, sr1 = sf.read(signals_dir / "ess_48k.wav", dtype="float32")
    inv_sweep, sr2 = sf.read(signals_dir / "ess_inv_48k.wav", dtype="float32")
    if not (sr1 == sr2 == FS):
        raise ValueError(f"Expected {FS} Hz signals, got {sr1} and {sr2}")

    base_L_track, base_R_track = sequential_tracks(sweep, FS, gap_sec=0.20)
    record_len = len(base_L_track)

    rng = np.random.default_rng(RNG_SEED)

    X_rows = []
    y_bin_rows = []
    y_sub_rows = []
    y_tri_rows = []
    sev_rows = []
    feat_names = None

    total = N_PASS + len(SIMPLE_DEFECT_CLASSES) * N_PER_SIMPLE_DEFECT + N_MULTI_DEFECT
    pbar = trange(total)

    # PASS
    n_pass_near = int(round(N_PASS * NEAR_SPEC_RATIO_PASS))
    pass_flags = ([False] * (N_PASS - n_pass_near)) + ([True] * n_pass_near)

    for near_spec in pass_flags:
        seed = int(rng.integers(0, 2**31 - 1))
        local_rng = np.random.default_rng(seed)

        defects, labels = sample_pass_case(local_rng, near_spec)
        absorption = float(local_rng.uniform(*ROOM_ABS_RANGE))
        max_order = int(local_rng.integers(MAX_ORDER_RANGE[0], MAX_ORDER_RANGE[1]))
        bg_noise_db = float(local_rng.uniform(*BG_NOISE_RANGE_DB))

        rec = simulate_playback(
            record_len=record_len,
            fs=FS,
            sweep_L=base_L_track,
            sweep_R=base_R_track,
            absorption=absorption,
            max_order=max_order,
            bg_noise_db=bg_noise_db,
            defects=defects,
            seed=seed,
        )

        feats = compute_case_features(rec, inv_sweep, len(sweep), FS)
        feat_names = add_sample(X_rows, y_bin_rows, y_sub_rows, y_tri_rows, sev_rows, feat_names, feats, labels)
        pbar.update(1)

    # SIMPLE DEFECTS
    for cls in SIMPLE_DEFECT_CLASSES:
        n_near = int(round(N_PER_SIMPLE_DEFECT * NEAR_SPEC_RATIO_SIMPLE))
        flags = ([False] * (N_PER_SIMPLE_DEFECT - n_near)) + ([True] * n_near)

        for near_spec in flags:
            seed = int(rng.integers(0, 2**31 - 1))
            local_rng = np.random.default_rng(seed)

            defects, labels = sample_simple_defect_case(local_rng, cls, near_spec)
            absorption = float(local_rng.uniform(*ROOM_ABS_RANGE))
            max_order = int(local_rng.integers(MAX_ORDER_RANGE[0], MAX_ORDER_RANGE[1]))
            bg_noise_db = float(local_rng.uniform(*BG_NOISE_RANGE_DB))

            rec = simulate_playback(
                record_len=record_len,
                fs=FS,
                sweep_L=base_L_track,
                sweep_R=base_R_track,
                absorption=absorption,
                max_order=max_order,
                bg_noise_db=bg_noise_db,
                defects=defects,
                seed=seed,
            )

            feats = compute_case_features(rec, inv_sweep, len(sweep), FS)
            feat_names = add_sample(X_rows, y_bin_rows, y_sub_rows, y_tri_rows, sev_rows, feat_names, feats, labels)
            pbar.update(1)

    # MULTI_DEFECT
    n_multi_near = int(round(N_MULTI_DEFECT * NEAR_SPEC_RATIO_MULTI))
    multi_flags = ([False] * (N_MULTI_DEFECT - n_multi_near)) + ([True] * n_multi_near)

    for near_spec in multi_flags:
        seed = int(rng.integers(0, 2**31 - 1))
        local_rng = np.random.default_rng(seed)

        defects, labels = sample_multi_defect_case(local_rng, near_spec)
        absorption = float(local_rng.uniform(*ROOM_ABS_RANGE))
        max_order = int(local_rng.integers(MAX_ORDER_RANGE[0], MAX_ORDER_RANGE[1]))
        bg_noise_db = float(local_rng.uniform(*BG_NOISE_RANGE_DB))

        rec = simulate_playback(
            record_len=record_len,
            fs=FS,
            sweep_L=base_L_track,
            sweep_R=base_R_track,
            absorption=absorption,
            max_order=max_order,
            bg_noise_db=bg_noise_db,
            defects=defects,
            seed=seed,
        )

        feats = compute_case_features(rec, inv_sweep, len(sweep), FS)
        feat_names = add_sample(X_rows, y_bin_rows, y_sub_rows, y_tri_rows, sev_rows, feat_names, feats, labels)
        pbar.update(1)

    try:
        pbar.close()
    except Exception:
        pass

    X = np.asarray(X_rows, dtype=np.float32)
    y_bin = np.asarray(y_bin_rows)
    y_sub = np.asarray(y_sub_rows)
    y_tri = np.asarray(y_tri_rows)
    sev = np.asarray(sev_rows, dtype=np.float32)

    n = len(y_bin)
    idx = np.arange(n)
    split_rng = np.random.default_rng(2025)
    split_rng.shuffle(idx)

    n_train = int(0.6 * n)
    n_cal = int(0.2 * n)

    idx_train = idx[:n_train]
    idx_cal = idx[n_train:n_train + n_cal]
    idx_test = idx[n_train + n_cal:]

    dataset = {
        "X": X,
        "y_bin": y_bin,
        "y_sub": y_sub,
        "y_tri": y_tri,
        "sev": sev,
        "feat_names": feat_names,
        "classes_bin": ["PASS", "DEFECT"],
        "classes_sub": ["PASS"] + ALL_DEFECT_CLASSES,
        "classes_tri": ["PASS", "DELAY", "EQ_TILT", "XTALK", "COMPLEX"],
        "idx_train": idx_train,
        "idx_cal": idx_cal,
        "idx_test": idx_test,
        "meta": {
            "n_pass": N_PASS,
            "n_per_simple_defect": N_PER_SIMPLE_DEFECT,
            "n_multi_defect": N_MULTI_DEFECT,
            "near_spec_ratio_pass": NEAR_SPEC_RATIO_PASS,
            "near_spec_ratio_simple": NEAR_SPEC_RATIO_SIMPLE,
            "near_spec_ratio_multi": NEAR_SPEC_RATIO_MULTI,
            "fs": FS,
            "seed": RNG_SEED,
            "feature_version": "binary-triage-v2",
        },
    }

    dump(dataset, out_dir / "dataset_step4_full.joblib")

    print("Binary counts:", dict(zip(*np.unique(y_bin, return_counts=True))))
    print("Subtype counts:", dict(zip(*np.unique(y_sub, return_counts=True))))
    print("Triage counts:", dict(zip(*np.unique(y_tri, return_counts=True))))
    print("X shape:", X.shape)
    print("Saved:", out_dir / "dataset_step4_full.joblib")