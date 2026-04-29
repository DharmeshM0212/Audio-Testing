import argparse
import json
import time
from pathlib import Path

import numpy as np
from joblib import load

from feature_extract import extract_features


SPEC_DEFAULT = {
    "delay_mismatch_ms_max": 1.0,
    "tilt_diff_db_per_oct_max": 3.0,
    "bass_mismatch_db_max": 8.0,
    "presence_mismatch_db_max": 6.0,
    "treble_mismatch_db_max": 8.0,
    "fr_var_max_db_max": 45.0,
    "leakage_proxy_max_db_warn": 10.0,
    "late_energy_ratio_max_db_warn": 8.0,
    "snr_proxy_min_db_warn": 0.0,
}


def _safe_float(x, default=0.0):
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return default
    except Exception:
        return default


def evaluate_qc(features, spec=None):
    if spec is None:
        spec = SPEC_DEFAULT

    fail_reasons = []
    warning_reasons = []

    def val(name, default=0.0):
        return _safe_float(features.get(name, default), default)

    if val("delay_mismatch_ms") > spec["delay_mismatch_ms_max"]:
        fail_reasons.append(
            f"Delay mismatch too high: {val('delay_mismatch_ms'):.3f} ms "
            f"(limit {spec['delay_mismatch_ms_max']:.3f} ms)"
        )

    if val("tilt_diff_db_per_oct") > spec["tilt_diff_db_per_oct_max"]:
        fail_reasons.append(
            f"Spectral tilt mismatch too high: {val('tilt_diff_db_per_oct'):.3f} dB/oct "
            f"(limit {spec['tilt_diff_db_per_oct_max']:.3f} dB/oct)"
        )

    if val("bass_mismatch_db") > spec["bass_mismatch_db_max"]:
        fail_reasons.append(
            f"Bass-band mismatch too high: {val('bass_mismatch_db'):.3f} dB "
            f"(limit {spec['bass_mismatch_db_max']:.3f} dB)"
        )

    if val("presence_mismatch_db") > spec["presence_mismatch_db_max"]:
        fail_reasons.append(
            f"Presence-band mismatch too high: {val('presence_mismatch_db'):.3f} dB "
            f"(limit {spec['presence_mismatch_db_max']:.3f} dB)"
        )

    if val("treble_mismatch_db") > spec["treble_mismatch_db_max"]:
        fail_reasons.append(
            f"Treble-band mismatch too high: {val('treble_mismatch_db'):.3f} dB "
            f"(limit {spec['treble_mismatch_db_max']:.3f} dB)"
        )

    if val("fr_var_max_db") > spec["fr_var_max_db_max"]:
        fail_reasons.append(
            f"Frequency-response variance too high: {val('fr_var_max_db'):.3f} "
            f"(limit {spec['fr_var_max_db_max']:.3f})"
        )

    if val("leakage_proxy_max_db") > spec["leakage_proxy_max_db_warn"]:
        warning_reasons.append(
            f"Leakage proxy elevated: {val('leakage_proxy_max_db'):.3f} dB "
            f"(warning above {spec['leakage_proxy_max_db_warn']:.3f} dB)"
        )

    if val("late_energy_ratio_max_db") > spec["late_energy_ratio_max_db_warn"]:
        warning_reasons.append(
            f"Late-energy/distortion proxy elevated: {val('late_energy_ratio_max_db'):.3f} dB "
            f"(warning above {spec['late_energy_ratio_max_db_warn']:.3f} dB)"
        )

    if val("snr_proxy_min_db") < spec["snr_proxy_min_db_warn"]:
        warning_reasons.append(
            f"SNR proxy is low: {val('snr_proxy_min_db'):.3f} dB "
            f"(warning below {spec['snr_proxy_min_db_warn']:.3f} dB)"
        )

    verdict = "PASS" if len(fail_reasons) == 0 else "FAIL"

    return {
        "verdict": verdict,
        "num_fail_reasons": len(fail_reasons),
        "num_warning_reasons": len(warning_reasons),
        "fail_reasons": fail_reasons,
        "warning_reasons": warning_reasons,
        "spec": spec,
        "feature_snapshot": {
            "delay_mismatch_ms": val("delay_mismatch_ms"),
            "tilt_diff_db_per_oct": val("tilt_diff_db_per_oct"),
            "bass_mismatch_db": val("bass_mismatch_db"),
            "lowmid_mismatch_db": val("lowmid_mismatch_db"),
            "presence_mismatch_db": val("presence_mismatch_db"),
            "treble_mismatch_db": val("treble_mismatch_db"),
            "fr_var_max_db": val("fr_var_max_db"),
            "leakage_proxy_max_db": val("leakage_proxy_max_db"),
            "late_energy_ratio_max_db": val("late_energy_ratio_max_db"),
            "snr_proxy_min_db": val("snr_proxy_min_db"),
        },
    }


def probs_to_dict(classes, probs):
    return {cls: float(p) for cls, p in zip(classes, probs)}


def load_or_compute_features(project_dir: Path):
    outdir = project_dir / "out"
    json_path = outdir / "features_step4.json"

    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))

    ir_L = np.load(outdir / "IR_clean_L.npy")
    ir_R = np.load(outdir / "IR_clean_R.npy")
    return extract_features(ir_L, ir_R, fs=48000)


def align_feature_row(feats: dict, feat_names: list):
    x = np.array([float(feats.get(k, 0.0)) for k in feat_names], dtype=np.float32).reshape(1, -1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def get_binary_proba(bundle, Xb):
    probs_hgb = bundle["binary_hgb_cal"].predict_proba(Xb)
    probs_rf = bundle["binary_rf_cal"].predict_proba(Xb)
    return 0.5 * probs_hgb + 0.5 * probs_rf


def compute_binary_shap(bundle, Xb, feat_names_binary, topk=8):
    try:
        import shap

        model = bundle["binary_rf"]
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(Xb)

        sv = None

        # Case 1: list of per-class arrays
        if isinstance(shap_vals, list):
            if len(shap_vals) >= 2:
                sv = np.asarray(shap_vals[1][0], dtype=np.float64)
            elif len(shap_vals) == 1:
                sv = np.asarray(shap_vals[0][0], dtype=np.float64)

        else:
            arr = np.asarray(shap_vals)

            # Possible shapes:
            # (n_samples, n_features)
            # (n_classes, n_samples, n_features)
            # (n_samples, n_features, n_classes)
            if arr.ndim == 2:
                sv = np.asarray(arr[0], dtype=np.float64)
            elif arr.ndim == 3:
                if arr.shape[0] == 1:
                    sv = np.asarray(arr[0, 0], dtype=np.float64)
                elif arr.shape[0] >= 2:
                    sv = np.asarray(arr[1, 0], dtype=np.float64)
                elif arr.shape[-1] >= 2:
                    sv = np.asarray(arr[0, :, 1], dtype=np.float64)

        if sv is None:
            raise RuntimeError(f"Unsupported SHAP output structure: type={type(shap_vals)}")

        ranked = sorted(
            zip(feat_names_binary, sv),
            key=lambda kv: abs(kv[1]),
            reverse=True
        )[:topk]

        return {
            "method": "SHAP TreeExplainer on binary_rf",
            "top_features": [{"name": k, "shap": float(v)} for k, v in ranked]
        }

    except Exception as e:
        return {
            "method": "SHAP unavailable",
            "error": str(e),
            "top_features": []
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-ml",
        action="store_true",
        help="Run ML even if guardrails fail hard."
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    outdir = project_dir / "out"
    outdir.mkdir(parents=True, exist_ok=True)

    bundle = load(outdir / "qc_multitask_calibrated_conformal.joblib")
    feats = load_or_compute_features(project_dir)

    guardrail_report = evaluate_qc(feats, spec=SPEC_DEFAULT)
    guardrail_verdict = guardrail_report["verdict"]

    final = {
        "unit_id": f"unit_{int(time.time())}",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features": feats,
        "guardrails": guardrail_report,
    }

    if guardrail_verdict == "FAIL" and not args.force_ml:
        final["ai_used"] = False
        final["verdict"] = "FAIL"
        final["explanation"] = "Hard guardrail failure. ML skipped."
        out_json = outdir / "qc_result_step4.json"
        out_json.write_text(json.dumps(final, indent=2), encoding="utf-8")
        print(json.dumps(final, indent=2))
        print(f"\nSaved: {out_json}")
        return

    feat_names_model = bundle["feat_names"]
    feat_idx_binary = bundle["feat_idx_binary"]
    feat_idx_triage = bundle["feat_idx_triage"]

    x_full = align_feature_row(feats, feat_names_model)
    x_bin = x_full[:, feat_idx_binary]
    x_tri = x_full[:, feat_idx_triage]

    le_bin = bundle["label_encoder_bin"]
    defect_label = int(np.where(le_bin.classes_ == "DEFECT")[0][0])
    pass_label = int(np.where(le_bin.classes_ == "PASS")[0][0])

    probs_bin = get_binary_proba(bundle, x_bin)[0]
    defect_prob = float(probs_bin[defect_label])
    pass_prob = float(probs_bin[pass_label])

    defect_threshold = float(bundle["defect_threshold"])
    abstain_margin = float(bundle["abstain_margin"])

    pred_defect = defect_prob >= defect_threshold
    margin_dist = abs(defect_prob - defect_threshold)
    accepted = margin_dist > abstain_margin

    binary_pred_idx = defect_label if pred_defect else pass_label
    binary_pred = le_bin.inverse_transform([binary_pred_idx])[0]

    le_tri = bundle["label_encoder_triage"]

    triage_pred = None
    triage_probs = None
    if binary_pred == "DEFECT" or not accepted:
        tri_probs = bundle["triage_clf"].predict_proba(x_tri)[0]
        tri_idx = int(np.argmax(tri_probs))
        triage_pred = le_tri.inverse_transform([tri_idx])[0]
        triage_probs = probs_to_dict(le_tri.classes_, tri_probs)

    severities = {}
    for name, reg in bundle["sev_models"].items():
        severities[name] = float(reg.predict(x_tri)[0])

    feat_names_binary = [feat_names_model[i] for i in feat_idx_binary]
    shap_info = compute_binary_shap(bundle, x_bin, feat_names_binary, topk=8)

    if not accepted:
        verdict = "REVIEW"
        explanation = "Binary screener is near the abstention region; review recommended."
    else:
        if binary_pred == "PASS":
            verdict = "PASS" if guardrail_verdict == "PASS" else "REVIEW"
            explanation = (
                "ML screener accepts the unit as PASS."
                if guardrail_verdict == "PASS"
                else "ML suggests PASS but guardrails failed; manual review recommended."
            )
        else:
            verdict = "FAIL" if guardrail_verdict == "FAIL" else "REVIEW"
            explanation = (
                "ML screener flags the unit as DEFECT."
                if guardrail_verdict == "FAIL"
                else "ML flags a likely defect despite no hard guardrail failure; review recommended."
            )

    final["ai_used"] = True
    final["screening_model"] = {
        "pred_label": binary_pred,
        "defect_probability": defect_prob,
        "pass_probability": pass_prob,
        "probabilities": probs_to_dict(le_bin.classes_, probs_bin),
        "defect_threshold": defect_threshold,
        "abstain_margin": abstain_margin,
        "accepted": bool(accepted),
        "distance_to_threshold": float(margin_dist),
    }
    final["triage_model"] = {
        "pred_label": triage_pred,
        "probabilities": triage_probs,
    }
    final["severities"] = severities
    final["explainability"] = shap_info
    final["verdict"] = verdict
    final["explanation"] = explanation

    out_json = outdir / "qc_result_step4.json"
    out_json.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()