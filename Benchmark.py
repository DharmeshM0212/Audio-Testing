from pathlib import Path
from joblib import load
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


def safe_array(x, dtype=np.float32):
    x = np.asarray(x, dtype=dtype)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def align_columns(X, src_feat_names, dst_feat_names):
    name_to_idx = {n: i for i, n in enumerate(src_feat_names)}
    missing = [n for n in dst_feat_names if n not in name_to_idx]
    if missing:
        raise ValueError(
            "Dataset is missing features required by the model:\n"
            + "\n".join(missing)
        )
    cols = [name_to_idx[n] for n in dst_feat_names]
    return X[:, cols]


# ------------------------------------------------------------
# Manual deterministic baseline
# ------------------------------------------------------------

def manual_guardrail_predict(feats: dict):
    fail = False

    if float(feats.get("delay_mismatch_ms", 0.0)) > 1.0:
        fail = True
    if float(feats.get("tilt_diff_db_per_oct", 0.0)) > 3.0:
        fail = True
    if float(feats.get("bass_mismatch_db", 0.0)) > 8.0:
        fail = True
    if float(feats.get("presence_mismatch_db", 0.0)) > 6.0:
        fail = True
    if float(feats.get("treble_mismatch_db", 0.0)) > 8.0:
        fail = True
    if float(feats.get("fr_var_max_db", 0.0)) > 45.0:
        fail = True

    return "DEFECT" if fail else "PASS"


def manual_triage_predict(feats: dict):
    delay = float(feats.get("delay_mismatch_ms", 0.0))
    tilt = float(feats.get("tilt_diff_db_per_oct", 0.0))
    leakage = float(feats.get("leakage_proxy_max_db", 0.0))

    hits = []
    if delay > 1.0:
        hits.append("DELAY")
    if tilt > 3.0:
        hits.append("EQ_TILT")
    if leakage > 10.0:
        hits.append("XTALK")

    if len(hits) == 0:
        return "COMPLEX"
    if len(hits) == 1:
        return hits[0]
    return "COMPLEX"


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"

    ds = load(out_dir / "dataset_step4_full.joblib")
    bundle = load(out_dir / "qc_multitask_calibrated_conformal.joblib")

    X = safe_array(ds["X"])
    feat_names_ds = list(ds["feat_names"])
    y_bin = np.asarray(ds["y_bin"])
    y_tri = np.asarray(ds["y_tri"])

    idx_test = np.asarray(ds["idx_test"], dtype=int)

    Xt = X[idx_test]
    yb_test = y_bin[idx_test]
    yt_test = y_tri[idx_test]

    # ========================================================
    # 1) Manual baseline
    # ========================================================
    yb_manual = []
    yt_manual = []

    for row in Xt:
        feats = {k: float(v) for k, v in zip(feat_names_ds, row)}
        yb_manual.append(manual_guardrail_predict(feats))
        yt_manual.append(manual_triage_predict(feats))

    yb_manual = np.asarray(yb_manual)
    yt_manual = np.asarray(yt_manual)

    print("=== MANUAL GUARDRAIL BASELINE: PASS/DEFECT ===")
    print(f"Accuracy           : {accuracy_score(yb_test, yb_manual):.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy_score(yb_test, yb_manual):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yb_test, yb_manual, labels=["DEFECT", "PASS"]))
    print()
    print(classification_report(yb_test, yb_manual, labels=["DEFECT", "PASS"], digits=4))

    tri_mask = yt_test != "PASS"
    yt_test_tri = yt_test[tri_mask].copy()
    yt_test_tri = np.where(yt_test_tri == "MULTI_DEFECT", "COMPLEX", yt_test_tri)
    yt_manual_tri = yt_manual[tri_mask]

    print("=== MANUAL GUARDRAIL BASELINE: TRIAGE ON DEFECTIVE UNITS ===")
    print(f"Accuracy           : {accuracy_score(yt_test_tri, yt_manual_tri):.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy_score(yt_test_tri, yt_manual_tri):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yt_test_tri, yt_manual_tri, labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"]))
    print()
    print(classification_report(
        yt_test_tri,
        yt_manual_tri,
        labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"],
        digits=4
    ))

    # ========================================================
    # 2) ML binary screening
    # ========================================================
    feat_names_model = bundle["feat_names"]
    feat_idx_binary = bundle["feat_idx_binary"]
    feat_idx_triage = bundle["feat_idx_triage"]

    X_aligned = align_columns(Xt, feat_names_ds, feat_names_model)

    Xb = X_aligned[:, feat_idx_binary]
    Xt_triage_all = X_aligned[:, feat_idx_triage]

    le_bin = bundle["label_encoder_bin"]
    defect_label = int(np.where(le_bin.classes_ == "DEFECT")[0][0])
    pass_label = int(np.where(le_bin.classes_ == "PASS")[0][0])

    probs_hgb = bundle["binary_hgb_cal"].predict_proba(Xb)
    probs_rf = bundle["binary_rf_cal"].predict_proba(Xb)
    probs_bin = 0.5 * probs_hgb + 0.5 * probs_rf

    defect_probs = probs_bin[:, defect_label]
    defect_threshold = float(bundle["defect_threshold"])
    abstain_margin = float(bundle["abstain_margin"])

    pred_defect01 = (defect_probs >= defect_threshold).astype(int)
    pred_bin_idx = np.where(pred_defect01 == 1, defect_label, pass_label)
    yb_pred = le_bin.inverse_transform(pred_bin_idx)

    print("=== ML SCREENING: PASS/DEFECT (ALL TEST CASES) ===")
    print(f"Accuracy           : {accuracy_score(yb_test, yb_pred):.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy_score(yb_test, yb_pred):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yb_test, yb_pred, labels=["DEFECT", "PASS"]))
    print()
    print(classification_report(yb_test, yb_pred, labels=["DEFECT", "PASS"], digits=4))

    accept_mask = np.abs(defect_probs - defect_threshold) > abstain_margin
    yb_test_acc = yb_test[accept_mask]
    yb_pred_acc = yb_pred[accept_mask]

    print("=== ML SCREENING: ACCEPTED CASES ONLY ===")
    print(f"Coverage           : {float(np.mean(accept_mask)):.4f}")
    print(f"Accuracy           : {accuracy_score(yb_test_acc, yb_pred_acc):.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy_score(yb_test_acc, yb_pred_acc):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yb_test_acc, yb_pred_acc, labels=["DEFECT", "PASS"]))
    print()
    print(classification_report(yb_test_acc, yb_pred_acc, labels=["DEFECT", "PASS"], digits=4))

    # Headline screening metrics saved from classifier
    sm = bundle.get("screening_metrics", {})
    if sm:
        print("=== SCREENING HEADLINE METRICS ===")
        for key in [
            "roc_auc",
            "pr_auc",
            "overall_accuracy",
            "overall_balanced_accuracy",
            "accepted_accuracy",
            "accepted_balanced_accuracy",
            "coverage",
        ]:
            if key in sm:
                print(f"{key:30s}: {float(sm[key]):.4f}")
        print()

    # ========================================================
    # 3) ML triage
    # ========================================================
    triage_mask = yt_test != "PASS"
    yt_test_tri = yt_test[triage_mask].copy()
    yt_test_tri = np.where(yt_test_tri == "MULTI_DEFECT", "COMPLEX", yt_test_tri)

    Xt_tri = Xt_triage_all[triage_mask]

    le_tri = bundle["label_encoder_triage"]
    yt_pred_tri_idx = bundle["triage_clf"].predict(Xt_tri)
    yt_pred_tri = le_tri.inverse_transform(yt_pred_tri_idx)

    print("=== ML TRIAGE ON DEFECTIVE UNITS ===")
    print(f"Accuracy           : {accuracy_score(yt_test_tri, yt_pred_tri):.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy_score(yt_test_tri, yt_pred_tri):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(yt_test_tri, yt_pred_tri, labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"]))
    print()
    print(classification_report(
        yt_test_tri,
        yt_pred_tri,
        labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"],
        digits=4
    ))

    # ========================================================
    # 4) Summary
    # ========================================================
    manual_bin_bal = balanced_accuracy_score(yb_test, yb_manual)
    ml_bin_bal = balanced_accuracy_score(yb_test, yb_pred)
    ml_bin_acc_bal = balanced_accuracy_score(yb_test_acc, yb_pred_acc)

    manual_tri_bal = balanced_accuracy_score(yt_test_tri, yt_manual_tri)
    ml_tri_bal = balanced_accuracy_score(yt_test_tri, yt_pred_tri)

    print("=== SUMMARY ===")
    print(f"Guardrails balanced accuracy (binary)      : {manual_bin_bal:.4f}")
    print(f"ML screening balanced accuracy (binary)    : {ml_bin_bal:.4f}")
    print(f"ML accepted-case balanced accuracy         : {ml_bin_acc_bal:.4f}")
    print(f"Accepted-case coverage                     : {float(np.mean(accept_mask)):.4f}")
    print(f"Guardrails balanced accuracy (triage)      : {manual_tri_bal:.4f}")
    print(f"ML triage balanced accuracy                : {ml_tri_bal:.4f}")

    if sm:
        uplift_bin = float(sm["overall_balanced_accuracy"]) - manual_bin_bal
        uplift_tri = ml_tri_bal - manual_tri_bal
        print(f"Binary uplift over guardrails              : {uplift_bin:.4f}")
        print(f"Triage uplift over guardrails              : {uplift_tri:.4f}")


if __name__ == "__main__":
    main()