import math

from app.agents.state import MortalityAgentState


CLINICAL_RANGES = {
    "heart_rate_mean": (60, 100),
    "resp_rate_mean": (12, 20),
    "spo2_mean": (95, 100),
    "map_mean": (70, 100),
    "lactate_mean": (0.5, 2.0),
    "creatinine_mean": (0.6, 1.3),
    "hemoglobin_mean": (12, 17.5),
    "platelets_mean": (150, 450),
    "wbc_mean": (4, 11),
}


def clinical_agent(state: MortalityAgentState):

    print("\nCLINICAL AGENT STARTED")

    features = state.get("features", {})

    if not features:
        return {
            "error": "Clinical features not available"
        }

    findings = []
    abnormal_features = []
    missing_features = []

    for feature, (lower, upper) in CLINICAL_RANGES.items():

        value = features.get(feature)

        if value is None or not math.isfinite(float(value)):

            missing_features.append(feature)

            findings.append({
                "feature": feature,
                "value": None,
                "status": "missing"
            })

            continue

        value = float(value)

        if value < lower:
            status = "low"

        elif value > upper:
            status = "high"

        else:
            status = "within_range"

        finding = {
            "feature": feature,
            "value": round(value, 2),
            "reference_min": lower,
            "reference_max": upper,
            "status": status,
        }

        findings.append(finding)

        if status in ["low", "high"]:
            abnormal_features.append(finding)

    clinical_summary = {
        "total_features_checked": len(CLINICAL_RANGES),
        "abnormal_count": len(abnormal_features),
        "missing_count": len(missing_features),
        "findings": findings,
        "abnormal_features": abnormal_features,
        "missing_features": missing_features,
    }

    print("Clinical analysis completed")

    return {
        "clinical_summary": clinical_summary
    }