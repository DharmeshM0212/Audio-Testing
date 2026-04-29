from pathlib import Path
import json
import numpy as np
from joblib import load
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def safe_array(x, dtype=np.float32):
    x = np.asarray(x, dtype=dtype)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def align_columns(X, src_feat_names, dst_feat_names):
    name_to_idx = {n: i for i, n in enumerate(src_feat_names)}
    cols = [name_to_idx[n] for n in dst_feat_names]
    return X[:, cols]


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


def get_binary_proba(bundle, Xb):
    probs_hgb = bundle["binary_hgb_cal"].predict_proba(Xb)
    probs_rf = bundle["binary_rf_cal"].predict_proba(Xb)
    return 0.5 * probs_hgb + 0.5 * probs_rf


def save_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_bar_chart(labels, values, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_chart(names, values, title, path, topk=12):
    order = np.argsort(values)[::-1][:topk]
    names_sorted = [names[i] for i in order]
    vals_sorted = [float(values[i]) for i in order]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(names_sorted))
    ax.barh(y, vals_sorted)
    ax.set_yticks(y)
    ax.set_yticklabels(names_sorted)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"
    figs_dir = out_dir / "report_figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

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

    # ---------------------------------------------------------
    # Manual baseline
    # ---------------------------------------------------------
    yb_manual = []
    yt_manual = []
    for row in Xt:
        feats = {k: float(v) for k, v in zip(feat_names_ds, row)}
        yb_manual.append(manual_guardrail_predict(feats))
        yt_manual.append(manual_triage_predict(feats))

    yb_manual = np.asarray(yb_manual)
    yt_manual = np.asarray(yt_manual)

    manual_bin_bal = balanced_accuracy_score(yb_test, yb_manual)

    tri_mask = yt_test != "PASS"
    yt_test_tri = yt_test[tri_mask].copy()
    yt_test_tri = np.where(yt_test_tri == "MULTI_DEFECT", "COMPLEX", yt_test_tri)
    yt_manual_tri = yt_manual[tri_mask]
    manual_tri_bal = balanced_accuracy_score(yt_test_tri, yt_manual_tri)

    # ---------------------------------------------------------
    # ML binary
    # ---------------------------------------------------------
    feat_names_model = bundle["feat_names"]
    feat_idx_binary = bundle["feat_idx_binary"]
    feat_idx_triage = bundle["feat_idx_triage"]

    X_aligned = align_columns(Xt, feat_names_ds, feat_names_model)
    Xb = X_aligned[:, feat_idx_binary]
    Xt_triage_all = X_aligned[:, feat_idx_triage]

    le_bin = bundle["label_encoder_bin"]
    defect_label = int(np.where(le_bin.classes_ == "DEFECT")[0][0])
    pass_label = int(np.where(le_bin.classes_ == "PASS")[0][0])

    probs_bin = get_binary_proba(bundle, Xb)
    defect_probs = probs_bin[:, defect_label]

    defect_threshold = float(bundle["defect_threshold"])
    abstain_margin = float(bundle["abstain_margin"])

    pred_defect01 = (defect_probs >= defect_threshold).astype(int)
    pred_bin_idx = np.where(pred_defect01 == 1, defect_label, pass_label)
    yb_pred = le_bin.inverse_transform(pred_bin_idx)

    ml_bin_bal = balanced_accuracy_score(yb_test, yb_pred)

    accept_mask = np.abs(defect_probs - defect_threshold) > abstain_margin
    yb_test_acc = yb_test[accept_mask]
    yb_pred_acc = yb_pred[accept_mask]
    ml_bin_acc_bal = balanced_accuracy_score(yb_test_acc, yb_pred_acc)
    coverage = float(np.mean(accept_mask))

    y_test_def01 = (yb_test == "DEFECT").astype(int)
    roc_fpr, roc_tpr, _ = roc_curve(y_test_def01, defect_probs)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test_def01, defect_probs)

    # ---------------------------------------------------------
    # ML triage
    # ---------------------------------------------------------
    le_tri = bundle["label_encoder_triage"]
    Xt_tri = Xt_triage_all[tri_mask]
    yt_pred_tri_idx = bundle["triage_clf"].predict(Xt_tri)
    yt_pred_tri = le_tri.inverse_transform(yt_pred_tri_idx)
    ml_tri_bal = balanced_accuracy_score(yt_test_tri, yt_pred_tri)

    # ---------------------------------------------------------
    # Confusion matrices
    # ---------------------------------------------------------
    cm_bin = confusion_matrix(yb_test, yb_pred, labels=["DEFECT", "PASS"])
    cm_tri = confusion_matrix(
        yt_test_tri,
        yt_pred_tri,
        labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"]
    )

    save_confusion_matrix(
        cm_bin,
        labels=["DEFECT", "PASS"],
        title="Binary Screening Confusion Matrix",
        path=figs_dir / "binary_confusion_matrix.png",
    )
    save_confusion_matrix(
        cm_tri,
        labels=["COMPLEX", "DELAY", "EQ_TILT", "XTALK"],
        title="Defect Triage Confusion Matrix",
        path=figs_dir / "triage_confusion_matrix.png",
    )

    # ---------------------------------------------------------
    # Uplift chart
    # ---------------------------------------------------------
    save_bar_chart(
        labels=["Guardrails Binary", "ML Binary", "ML Accepted", "Guardrails Triage", "ML Triage"],
        values=[manual_bin_bal, ml_bin_bal, ml_bin_acc_bal, manual_tri_bal, ml_tri_bal],
        title="Guardrails vs ML Performance",
        ylabel="Balanced Accuracy",
        path=figs_dir / "guardrails_vs_ml_uplift.png",
    )

    # ---------------------------------------------------------
    # ROC curve
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc_fpr, roc_tpr, label=f"ROC-AUC = {bundle['screening_metrics']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title("Binary Screening ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "roc_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # PR curve
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(pr_rec, pr_prec, label=f"PR-AUC = {bundle['screening_metrics']['pr_auc']:.3f}")
    ax.set_title("Binary Screening Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "pr_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Coverage vs quality
    # ---------------------------------------------------------
    thresholds = np.linspace(0.25, 0.75, 101)
    margins = [0.00, 0.03, 0.05, 0.07, 0.10]

    covs = []
    bals = []

    for margin in margins:
        best_bal = None
        best_cov = None
        for thr in thresholds:
            pred = (defect_probs >= thr).astype(int)
            accept = np.abs(defect_probs - thr) > margin
            if np.sum(accept) < 10:
                continue

            y_true = (yb_test == "DEFECT").astype(int)[accept]
            bal = balanced_accuracy_score(y_true, pred[accept])
            cov = float(np.mean(accept))

            if best_bal is None or bal > best_bal:
                best_bal = bal
                best_cov = cov

        if best_bal is not None:
            covs.append(best_cov)
            bals.append(best_bal)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(covs, bals, marker="o")
    ax.set_title("Coverage vs Accepted-Case Balanced Accuracy")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accepted-Case Balanced Accuracy")
    fig.tight_layout()
    fig.savefig(figs_dir / "coverage_vs_quality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------
    # Feature importance chart
    # ---------------------------------------------------------
    feat_names_binary = [feat_names_model[i] for i in feat_idx_binary]
    # Use RF feature_importances_ for a stable plot
    importances = bundle["binary_rf"].feature_importances_
    save_feature_importance_chart(
        feat_names_binary,
        importances,
        title="Top Binary Screening Features",
        path=figs_dir / "binary_feature_importance.png",
        topk=12,
    )

    # ---------------------------------------------------------
    # Summary JSON
    # ---------------------------------------------------------
    summary = {
        "manual_binary_balanced_accuracy": float(manual_bin_bal),
        "ml_binary_balanced_accuracy": float(ml_bin_bal),
        "ml_accepted_balanced_accuracy": float(ml_bin_acc_bal),
        "accepted_case_coverage": float(coverage),
        "manual_triage_balanced_accuracy": float(manual_tri_bal),
        "ml_triage_balanced_accuracy": float(ml_tri_bal),
        "binary_uplift_over_guardrails": float(ml_bin_bal - manual_bin_bal),
        "triage_uplift_over_guardrails": float(ml_tri_bal - manual_tri_bal),
        "roc_auc": float(bundle["screening_metrics"]["roc_auc"]),
        "pr_auc": float(bundle["screening_metrics"]["pr_auc"]),
    }
    (figs_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("Saved report artifacts:")
    for p in sorted(figs_dir.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()