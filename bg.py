from pathlib import Path
from joblib import dump, load
import numpy as np


def safe_array(x, dtype=np.float32):
    x = np.asarray(x, dtype=dtype)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"

    ds = load(out_dir / "dataset_step4_full.joblib")
    bundle = load(out_dir / "qc_multitask_calibrated_conformal.joblib")

    X = safe_array(ds["X"])
    idx_train = np.asarray(ds["idx_train"], dtype=int)

    feat_idx_binary = bundle["feat_idx_binary"]
    feat_names = bundle["feat_names"]
    feat_names_binary = [feat_names[i] for i in feat_idx_binary]

    X_train_bin = X[idx_train][:, feat_idx_binary]

    # Stable random subset for SHAP background
    rng = np.random.default_rng(123)
    n_bg = min(128, len(X_train_bin))
    bg_idx = rng.choice(len(X_train_bin), size=n_bg, replace=False)
    X_bg = X_train_bin[bg_idx]

    payload = {
        "X_bg": X_bg,
        "feat_idx_binary": feat_idx_binary,
        "feat_names_binary": feat_names_binary,
        "source": "dataset_step4_full.joblib",
        "n_background": int(n_bg),
        "seed": 123,
    }

    dump(payload, out_dir / "shap_bg.joblib")

    print("Saved:")
    print("  out/shap_bg.joblib")
    print(f"Background shape: {X_bg.shape}")
    print("Binary features:")
    for name in feat_names_binary:
        print(f"  - {name}")


if __name__ == "__main__":
    main()