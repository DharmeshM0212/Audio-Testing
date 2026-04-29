import numpy as np

# Thresholds
SPEC_THRESH = {
    "latency_diff_ms": 7.0,
    "latency_ms_max": 25.0,
    "crosstalk_db_max": -18.0,  
    "tilt_diff_db": 2.0,
    "nl_ratio_max": 0.15
}

def check_spec_guardrails(features: dict) -> list:
    """
    Given a dict of features from Step 4.1, returns a list of fail reasons.
    """
    fails = []

    # Latency difference between ears
    if abs(features["dLR_ms"]) > SPEC_THRESH["latency_diff_ms"]:
        fails.append(f"Latency mismatch {features['dLR_ms']:.1f} ms > {SPEC_THRESH['latency_diff_ms']} ms")

    # Absolute per-ear latency
    if features["latL_ms"] > SPEC_THRESH["latency_ms_max"]:
        fails.append(f"L ear latency {features['latL_ms']:.1f} ms > {SPEC_THRESH['latency_ms_max']} ms")
    if features["latR_ms"] > SPEC_THRESH["latency_ms_max"]:
        fails.append(f"R ear latency {features['latR_ms']:.1f} ms > {SPEC_THRESH['latency_ms_max']} ms")

    
    if abs(features["tilt_diff"]) > SPEC_THRESH["tilt_diff_db"]:
        fails.append(f"Tilt diff {features['tilt_diff']:.1f} dB > {SPEC_THRESH['tilt_diff_db']} dB")

   
    if features["nl_L"] > SPEC_THRESH["nl_ratio_max"]:
        fails.append(f"L ear nonlinearity ratio {features['nl_L']:.2f} > {SPEC_THRESH['nl_ratio_max']}")
    if features["nl_R"] > SPEC_THRESH["nl_ratio_max"]:
        fails.append(f"R ear nonlinearity ratio {features['nl_R']:.2f} > {SPEC_THRESH['nl_ratio_max']}")

    
    if "xtalk_db" in features and features["xtalk_db"] > SPEC_THRESH["crosstalk_db_max"]:
        fails.append(f"Crosstalk {features['xtalk_db']:.1f} dB > {SPEC_THRESH['crosstalk_db_max']} dB")

    return fails


if __name__ == "__main__":
    
    good = {
        "latL_ms": 10.0, "latR_ms": 11.0, "dLR_ms": 1.0,
        "tilt_diff": 0.8, "nl_L": 0.05, "nl_R": 0.04
    }
    bad = {
        "latL_ms": 12.0, "latR_ms": 22.0, "dLR_ms": 9.5,
        "tilt_diff": 2.8, "nl_L": 0.17, "nl_R": 0.04
    }

    print("GOOD unit fails:", check_spec_guardrails(good))
    print("BAD unit fails:", check_spec_guardrails(bad))
