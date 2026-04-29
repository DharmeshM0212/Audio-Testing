from pathlib import Path

import numpy as np
from joblib import dump, load

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder


def safe_array(x, dtype=np.float32):
    x = np.asarray(x, dtype=dtype)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def balanced_weights(y_int: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y_int, return_counts=True)
    n = len(y_int)
    k = len(classes)
    wmap = {c: n / (k * cnt) for c, cnt in zip(classes, counts)}
    return np.asarray([wmap[c] for c in y_int], dtype=np.float32)


def get_feature_indices(feat_names, selected_names):
    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    return [name_to_idx[n] for n in selected_names if n in name_to_idx]


def tune_binary_operating_point(defect_probs_cal, y_cal_def01):
    best = None
    thresholds = np.linspace(0.25, 0.75, 101)
    margins = np.linspace(0.00, 0.08, 17)

    for thr in thresholds:
        for margin in margins:
            pred = (defect_probs_cal >= thr).astype(int)
            accept = np.abs(defect_probs_cal - thr) > margin

            overall_bal = balanced_accuracy_score(y_cal_def01, pred)

            if np.any(accept):
                accepted_bal = balanced_accuracy_score(y_cal_def01[accept], pred[accept])
                coverage = float(np.mean(accept))
            else:
                accepted_bal = 0.0
                coverage = 0.0

            defect_mask = y_cal_def01 == 1
            defect_recall = float(np.mean(pred[defect_mask] == 1)) if np.any(defect_mask) else 0.0

            score = (
                accepted_bal,
                overall_bal,
                defect_recall,
                coverage,
                -abs(thr - 0.5),
                -margin,
            )

            if best is None or score > best[0]:
                best = (score, thr, margin)

    _, thr, margin = best
    return float(thr), float(margin)


def print_top_importances(name, importances, feat_names, topk=12):
    order = np.argsort(importances)[::-1][:topk]
    print(f"=== TOP {topk} {name} FEATURES ===")
    for i, idx in enumerate(order, start=1):
        print(f"{i:2d}. {feat_names[idx]} : {float(importances[idx]):.6f}")
    print()


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"

    ds = load(out_dir / "dataset_step4_full.joblib")

    X = safe_array(ds["X"])
    y_bin_text = np.asarray(ds["y_bin"])
    y_tri_text = np.asarray(ds["y_tri"])
    sev = safe_array(ds["sev"])
    feat_names = list(ds["feat_names"])

    idx_train = np.asarray(ds["idx_train"], dtype=int)
    idx_cal = np.asarray(ds["idx_cal"], dtype=int)
    idx_test = np.asarray(ds["idx_test"], dtype=int)

    # ------------------------------------------------------------
    # Curated feature subsets
    # ------------------------------------------------------------
    # Binary = latest stronger screening subset
    binary_feature_names = [
        "delay_mismatch_ms",
        "latency_diff_signed_ms",
        "tilt_diff_db_per_oct",
        "tilt_diff_signed_db_per_oct",
        "bass_mismatch_db",
        "lowmid_mismatch_db",
        "presence_mismatch_db",
        "treble_mismatch_db",
        "bass_diff_signed_db",
        "lowmid_diff_signed_db",
        "presence_diff_signed_db",
        "treble_diff_signed_db",
        "spectral_mismatch_sum_db",
        "spectral_mismatch_max_db",
        "fr_var_max_db",
        "fr_var_diff_signed_db",
        "snr_proxy_min_db",
        "snr_diff_signed_db",
        "flatness_diff_signed",
        "channel_quality_gap_db",
        "leakage_proxy_max_db",
        "late_energy_ratio_max_db",
    ]

    # Triage = earlier stronger triage direction
    triage_feature_names = [
        "delay_mismatch_ms",
        "latency_diff_signed_ms",
        "tilt_diff_db_per_oct",
        "tilt_diff_signed_db_per_oct",
        "bass_mismatch_db",
        "lowmid_mismatch_db",
        "presence_mismatch_db",
        "treble_mismatch_db",
        "bass_diff_signed_db",
        "lowmid_diff_signed_db",
        "presence_diff_signed_db",
        "treble_diff_signed_db",
        "spectral_mismatch_sum_db",
        "spectral_mismatch_max_db",
        "fr_var_max_db",
        "fr_var_diff_signed_db",
        "snr_proxy_min_db",
        "snr_diff_signed_db",
        "flatness_diff_signed",
        "leakage_proxy_max_db",
        "late_energy_ratio_max_db",
        "leakage_diff_signed_db",
        "late_energy_diff_signed_db",
        "L_lowmid_db",
        "R_tilt_db_per_oct",
        "L_bass_db",
        "L_presence_db",
    ]

    feat_idx_binary = get_feature_indices(feat_names, binary_feature_names)
    feat_idx_triage = get_feature_indices(feat_names, triage_feature_names)

    X_bin = X[:, feat_idx_binary]
    X_tri = X[:, feat_idx_triage]

    # ============================================================
    # BINARY STAGE
    # ============================================================
    le_bin = LabelEncoder()
    le_bin.fit(ds["classes_bin"])

    yb_train = le_bin.transform(y_bin_text[idx_train])
    yb_cal = le_bin.transform(y_bin_text[idx_cal])
    yb_test = le_bin.transform(y_bin_text[idx_test])

    defect_label = int(np.where(le_bin.classes_ == "DEFECT")[0][0])
    pass_label = int(np.where(le_bin.classes_ == "PASS")[0][0])

    Xb_train = X_bin[idx_train]
    Xb_cal = X_bin[idx_cal]
    Xb_test = X_bin[idx_test]

    sample_w_bin = balanced_weights(yb_train)

    binary_hgb = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=260,
        max_depth=5,
        min_samples_leaf=16,
        l2_regularization=0.08,
        random_state=123,
    )
    binary_hgb.fit(Xb_train, yb_train, sample_weight=sample_w_bin)

    binary_rf = RandomForestClassifier(
        n_estimators=350,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=124,
        n_jobs=-1,
    )
    binary_rf.fit(Xb_train, yb_train)

    binary_hgb_cal = CalibratedClassifierCV(binary_hgb, method="sigmoid", cv="prefit")
    binary_rf_cal = CalibratedClassifierCV(binary_rf, method="sigmoid", cv="prefit")
    binary_hgb_cal.fit(Xb_cal, yb_cal)
    binary_rf_cal.fit(Xb_cal, yb_cal)

    probs_cal = 0.5 * binary_hgb_cal.predict_proba(Xb_cal) + 0.5 * binary_rf_cal.predict_proba(Xb_cal)
    probs_test = 0.5 * binary_hgb_cal.predict_proba(Xb_test) + 0.5 * binary_rf_cal.predict_proba(Xb_test)

    defect_probs_cal = probs_cal[:, defect_label]
    defect_probs_test = probs_test[:, defect_label]

    y_cal_def01 = (yb_cal == defect_label).astype(int)
    y_test_def01 = (yb_test == defect_label).astype(int)

    defect_threshold, abstain_margin = tune_binary_operating_point(defect_probs_cal, y_cal_def01)

    pred_test_def01 = (defect_probs_test >= defect_threshold).astype(int)
    pred_bin = np.where(pred_test_def01 == 1, defect_label, pass_label)

    overall_acc = accuracy_score(yb_test, pred_bin)
    overall_bal = balanced_accuracy_score(yb_test, pred_bin)

    accept_mask = np.abs(defect_probs_test - defect_threshold) > abstain_margin
    if np.any(accept_mask):
        accepted_acc = accuracy_score(yb_test[accept_mask], pred_bin[accept_mask])
        accepted_bal = balanced_accuracy_score(yb_test[accept_mask], pred_bin[accept_mask])
    else:
        accepted_acc = 0.0
        accepted_bal = 0.0

    coverage = float(np.mean(accept_mask))

    roc_auc = float(roc_auc_score(y_test_def01, defect_probs_test))
    pr_auc = float(average_precision_score(y_test_def01, defect_probs_test))

    print("=== BINARY TEST PERFORMANCE ===")
    print(f"Overall PASS/DEFECT accuracy     : {overall_acc:.4f}")
    print(f"Overall balanced accuracy        : {overall_bal:.4f}")
    print(f"Accepted-only accuracy           : {accepted_acc:.4f}")
    print(f"Accepted-only balanced accuracy  : {accepted_bal:.4f}")
    print(f"Coverage                         : {coverage:.4f}")
    print(f"DEFECT probability threshold     : {defect_threshold:.4f}")
    print(f"Abstain margin                   : ±{abstain_margin:.4f}")
    print(f"ROC-AUC                          : {roc_auc:.4f}")
    print(f"PR-AUC                           : {pr_auc:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yb_test, pred_bin))
    print()
    print(classification_report(yb_test, pred_bin, target_names=le_bin.classes_, digits=4))

    bin_perm = permutation_importance(
        binary_rf_cal,
        Xb_cal,
        yb_cal,
        n_repeats=5,
        random_state=123,
        scoring="balanced_accuracy",
    )
    print_top_importances(
        "BINARY",
        bin_perm.importances_mean,
        [feat_names[i] for i in feat_idx_binary],
        topk=min(12, len(feat_idx_binary)),
    )

    # ============================================================
    # TRIAGE STAGE
    # ============================================================
    tri_train_mask = y_tri_text[idx_train] != "PASS"
    tri_cal_mask = y_tri_text[idx_cal] != "PASS"
    tri_test_mask = y_tri_text[idx_test] != "PASS"

    Xt_train = X_tri[idx_train][tri_train_mask]
    Xt_cal = X_tri[idx_cal][tri_cal_mask]
    Xt_test = X_tri[idx_test][tri_test_mask]

    y_tri_train_text = y_tri_text[idx_train][tri_train_mask]
    y_tri_cal_text = y_tri_text[idx_cal][tri_cal_mask]
    y_tri_test_text = y_tri_text[idx_test][tri_test_mask]

    le_tri = LabelEncoder()
    le_tri.fit([c for c in ds["classes_tri"] if c != "PASS"])

    yt_train = le_tri.transform(y_tri_train_text)
    yt_cal = le_tri.transform(y_tri_cal_text)
    yt_test = le_tri.transform(y_tri_test_text)

    sample_w_tri = balanced_weights(yt_train)

    triage_clf = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=240,
        max_depth=6,
        min_samples_leaf=18,
        l2_regularization=0.10,
        random_state=321,
    )
    triage_clf.fit(Xt_train, yt_train, sample_weight=sample_w_tri)

    pred_tri_test = triage_clf.predict(Xt_test)
    tri_acc = accuracy_score(yt_test, pred_tri_test)
    tri_bal = balanced_accuracy_score(yt_test, pred_tri_test)

    print("=== DEFECT TRIAGE TEST PERFORMANCE ===")
    print(f"Triage accuracy                  : {tri_acc:.4f}")
    print(f"Triage balanced accuracy         : {tri_bal:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yt_test, pred_tri_test))
    print()
    print(classification_report(yt_test, pred_tri_test, target_names=le_tri.classes_, digits=4))

    tri_perm = permutation_importance(
        triage_clf,
        Xt_cal,
        yt_cal,
        n_repeats=5,
        random_state=321,
        scoring="balanced_accuracy",
    )
    print_top_importances(
        "TRIAGE",
        tri_perm.importances_mean,
        [feat_names[i] for i in feat_idx_triage],
        topk=min(12, len(feat_idx_triage)),
    )

    # ============================================================
    # Severity regressors
    # ============================================================
    sev_train = sev[idx_train][tri_train_mask]

    sev_models = {
        "delay_ms": RandomForestRegressor(
            n_estimators=220, random_state=123, min_samples_leaf=2, n_jobs=-1
        ),
        "tilt_db_per_oct": RandomForestRegressor(
            n_estimators=220, random_state=124, min_samples_leaf=2, n_jobs=-1
        ),
        "xtalk_db": RandomForestRegressor(
            n_estimators=220, random_state=125, min_samples_leaf=2, n_jobs=-1
        ),
    }

    sev_models["delay_ms"].fit(Xt_train, sev_train[:, 0])
    sev_models["tilt_db_per_oct"].fit(Xt_train, sev_train[:, 1])
    sev_models["xtalk_db"].fit(Xt_train, sev_train[:, 2])

    bundle = {
        "feat_names": feat_names,
        "feat_idx_binary": feat_idx_binary,
        "feat_idx_triage": feat_idx_triage,
        "bin_classes": list(le_bin.classes_),
        "triage_classes": list(le_tri.classes_),
        "label_encoder_bin": le_bin,
        "label_encoder_triage": le_tri,
        "binary_hgb": binary_hgb,
        "binary_rf": binary_rf,
        "binary_hgb_cal": binary_hgb_cal,
        "binary_rf_cal": binary_rf_cal,
        "triage_clf": triage_clf,
        "defect_threshold": float(defect_threshold),
        "abstain_margin": float(abstain_margin),
        "sev_models": sev_models,
        "screening_metrics": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "overall_accuracy": float(overall_acc),
            "overall_balanced_accuracy": float(overall_bal),
            "accepted_accuracy": float(accepted_acc),
            "accepted_balanced_accuracy": float(accepted_bal),
            "coverage": float(coverage),
        },
        "meta": {
            "triage_accuracy": float(tri_acc),
            "triage_balanced_accuracy": float(tri_bal),
        },
    }

    dump(bundle, out_dir / "qc_multitask_calibrated_conformal.joblib")
    print("Saved:")
    print("  out/qc_multitask_calibrated_conformal.joblib")


if __name__ == "__main__":
    main()