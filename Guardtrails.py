from pathlib import Path
import json
import math


SPEC = {
    # Primary hard QC thresholds
    "delay_mismatch_ms_max": 1.0,
    "tilt_diff_db_per_oct_max": 3.0,
    "bass_mismatch_db_max": 8.0,
    "presence_mismatch_db_max": 6.0,
    "treble_mismatch_db_max": 8.0,
    "fr_var_max_db_max": 45.0,

    # Secondary warning thresholds
    "leakage_proxy_max_db_warn": 10.0,
    "late_energy_ratio_max_db_warn": 8.0,
    "snr_proxy_min_db_warn": 0.0,
}


def _safe_float(x, default=0.0):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
        return default
    except Exception:
        return default


def load_features(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: _safe_float(v) for k, v in raw.items()}


def evaluate_qc(features, spec=None):
    if spec is None:
        spec = SPEC

    fail_reasons = []
    warning_reasons = []

    def val(name, default=0.0):
        return _safe_float(features.get(name, default), default)

    # -------------------------
    # Hard fail rules
    # -------------------------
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

    # -------------------------
    # Warning-only rules
    # -------------------------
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

    report = {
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

    return report


def save_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "out"

    features = load_features(out_dir / "features_step4.json")
    report = evaluate_qc(features, spec=SPEC)
    save_report(report, out_dir / "qc_report_v2.json")

    print("Saved:")
    print("  out/qc_report_v2.json")
    print(f"Verdict: {report['verdict']}")

    if report["fail_reasons"]:
        print("Fail reasons:")
        for r in report["fail_reasons"]:
            print(f"  - {r}")

    if report["warning_reasons"]:
        print("Warning reasons:")
        for r in report["warning_reasons"]:
            print(f"  - {r}")


if __name__ == "__main__":
    main()