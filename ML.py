from pathlib import Path
import numpy as np
from joblib import load, dump
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import classification_report, mean_absolute_error

root = Path(__file__).resolve().parents[1]
ds = load(root /"HEAD-TEST"/ "out" / "qc_dataset_step4.joblib")
X, y, sev, feat_names = ds["X"], ds["y"], ds["sev"], ds["feat_names"]

# Split once, reuse across heads (keeps evals comparable)
X_tr, X_te, y_tr, y_te, sev_tr, sev_te = train_test_split(
    X, y, sev, test_size=0.25, stratify=y, random_state=42
)

# ------------------------
# Classifier (defect TYPE)
# ------------------------
clf = HistGradientBoostingClassifier(
    learning_rate=0.06,
    max_depth=6,
    max_bins=255,
    l2_regularization=1e-3,
    early_stopping=True,
    random_state=42
)
clf.fit(X_tr, y_tr)
print("\n=== TYPE CLASSIFIER ===")
y_hat = clf.predict(X_te)
print(classification_report(y_te, y_hat))
classes_ = clf.classes_

# ------------------------------------
# Regressors (defect SEVERITIES)
# Monotonic constraints: vector same length as features
#  0 = no constraint, +1 increasing, -1 decreasing
# We’ll constrain two intuitive links:
#  - dLR_ms (interaural delay)  -> delay_ms  : +1
#  - tilt_diff                  -> tilt_db_per_oct : -1 (more positive diff => more negative tilt)
# If you want to skip constraints, set all zeros.
# ------------------------------------
mono_none = np.zeros(len(feat_names), dtype=int)

def idx(name):
    return feat_names.index(name)

mono_delay = mono_none.copy()
mono_delay[idx("dLR_ms")] = +1

mono_tilt = mono_none.copy()
mono_tilt[idx("tilt_diff")] = -1

# For xtalk, we’ll skip constraints by default (proxy features are weak).
mono_xtalk = mono_none.copy()

reg_delay = HistGradientBoostingRegressor(
    learning_rate=0.06, max_depth=6, max_bins=255,
    l2_regularization=1e-3, early_stopping=True, random_state=42,
    monotonic_cst=mono_delay
)
reg_tilt = HistGradientBoostingRegressor(
    learning_rate=0.06, max_depth=6, max_bins=255,
    l2_regularization=1e-3, early_stopping=True, random_state=42,
    monotonic_cst=mono_tilt
)
reg_xtalk = HistGradientBoostingRegressor(
    learning_rate=0.06, max_depth=6, max_bins=255,
    l2_regularization=1e-3, early_stopping=True, random_state=42,
    monotonic_cst=mono_xtalk
)

reg_delay.fit(X_tr, sev_tr[:,0])
reg_tilt.fit(X_tr,  sev_tr[:,1])
reg_xtalk.fit(X_tr, sev_tr[:,2])

pred_delay = reg_delay.predict(X_te)
pred_tilt  = reg_tilt.predict(X_te)
pred_xtalk = reg_xtalk.predict(X_te)

print("\n=== SEVERITY REGRESSORS (MAE) ===")
print("delay_ms   MAE:", mean_absolute_error(sev_te[:,0], pred_delay))
print("tilt_db    MAE:", mean_absolute_error(sev_te[:,1], pred_tilt))
print("xtalk_db   MAE:", mean_absolute_error(sev_te[:,2], pred_xtalk))

dump({
    "feat_names": feat_names,
    "classes": classes_,
    "clf": clf,
    "reg_delay": reg_delay,
    "reg_tilt": reg_tilt,
    "reg_xtalk": reg_xtalk
}, root / "HEAD-TEST"/"out" / "qc_multitask.joblib")

print("\nSaved: out/qc_multitask.joblib")
