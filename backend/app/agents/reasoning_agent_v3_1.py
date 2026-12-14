from collections.abc import Mapping
from copy import deepcopy
import math

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai

NEAR_THRESHOLD_PP = 1.0  # Descriptive sensitivity band from Phase 9.5.6.
REFERENCE_CSV_SHA256 = "0800060af14c83fd1bf759ea3b80b82ab7f4123cf3331c091ee7bae78848bd60"
PROVENANCE = {
    "model_version": "v3_1_random_forest",
    "experiment_id": engine.EXPERIMENT_ID,
    "model_sha256": engine.MODEL_SHA256,
    "configuration_sha256": engine.CONFIG_SHA256,
    "artifact_manifest_sha256": engine.ARTIFACT_MANIFEST_SHA256,
    "threshold": engine.THRESHOLD,
    "research_only": True,
}
LIMITATIONS = [
    "Research use only: retrospective MIMIC-IV model, not validated for clinical decision-making.",
    "Prediction target is in-hospital mortality using first-24-hour ICU feature summaries.",
    "Probability is the locked uncalibrated Random Forest output, not a guaranteed outcome.",
    "TreeSHAP contributions describe fitted model behavior relative to a background expectation; they are not causal effects.",
    "Empirical training P01/P99 quantiles are not clinical reference ranges or diagnostic limits.",
    "Missing measurements may affect predictions through both imputation and learned missingness patterns.",
    "The one-percentage-point threshold proximity flag is descriptive, not a confidence interval or a validated decision policy.",
]


class ReasoningIntegrityError(ValueError):
    """Evidence is missing or contradictory; do not issue reasoning."""


def _require(condition, message):
    if not condition:
        raise ReasoningIntegrityError(message)


def _mapping(value, name):
    _require(isinstance(value, Mapping), f"{name} must be a mapping.")
    return value


def _list(value, name):
    _require(isinstance(value, list), f"{name} must be a list.")
    return value


def _number(value, name):
    # Evidence from the inference modules is already JSON-compatible.
    _require(type(value) in (int, float), f"{name} must be numeric.")
    try:
        v = float(value)
    except (OverflowError, ValueError) as exc:
        raise ReasoningIntegrityError(f"{name} is not finite.") from exc
    _require(math.isfinite(v), f"{name} is not finite.")
    return v


def _close(value, expected, name, tol=xai.ADD_TOL):
    _require(math.isclose(_number(value, name), expected, abs_tol=tol, rel_tol=0),
             f"Inconsistent {name}.")


def _same_record(record, expected):
    for key, value in expected.items():
        _require(record.get(key) == value and
                 (type(value) is not bool or record.get(key) is value),
                 f"Evidence mismatch: {key}.")


def _count(record, key, expected):
    _require(type(record.get(key)) is int and record[key] == expected,
             f"Inconsistent {key}.")


def _missing(record):
    missing = _list(record.get("missing_features"), "missing_features")
    _require(all(isinstance(k, str) and k in engine.FEATURE_COLUMNS for k in missing),
             "Unknown missing feature.")
    _require(len(set(missing)) == len(missing) < 11, "Invalid missing feature count.")
    _count(record, "feature_count", 11)
    _count(record, "missing_count", len(missing))
    _count(record, "observed_feature_count", 11-len(missing))
    return set(missing)


def _verify_prediction(prediction):
    p = _mapping(prediction, "prediction")
    _same_record(p, PROVENANCE)
    _same_record(p, {
        "prediction_target": "In-hospital mortality",
        "observation_window_hours": 24,
        "probability_method": "uncalibrated",
        "threshold_rule": engine.THRESHOLD_RULE,
    })
    probability = _number(p.get("mortality_probability"), "mortality_probability")
    _require(0 <= probability <= 1, "Probability outside [0,1].")
    predicted_class = int(probability >= engine.THRESHOLD)
    _count(p, "predicted_class", predicted_class)
    _close(p.get("mortality_percentage"), round(probability*100, 2), "mortality_percentage")
    _close(p.get("absolute_threshold_distance"), abs(probability-engine.THRESHOLD),
           "absolute_threshold_distance")
    missing = _missing(p)
    _same_record(p, {
        "status": "accepted_with_warning" if missing else "accepted",
        "warnings": ["partial_missingness"] if missing else [],
        "risk_status": "at_or_above_threshold" if predicted_class else "below_threshold",
    })
    return probability, predicted_class, missing


def _verify_quality(report, status, missing):
    q = _mapping(report, "data_quality")
    _same_record(q, {
        "status": status, "errors": [], "research_only": True, "reference_verified": True,
        "reference_run_id": quality.REFERENCE_RUN_ID,
        "reference_metadata_sha256": quality.REFERENCE_METADATA_SHA256,
        "reference_csv_sha256": REFERENCE_CSV_SHA256,
    })
    _require(q.get("input_mode") in ("manual", "database"), "Unknown input mode.")
    _require(_missing(q) == missing, "Prediction and data-quality missingness disagree.")
    _close(q.get("completeness_fraction"), (11-len(missing))/11, "completeness_fraction")
    _count(q, "observed_vital_feature_count", len(set(quality.VITALS)-missing))
    _count(q, "observed_lab_feature_count", len(set(quality.LABS)-missing))
    outliers = _list(q.get("outside_training_range_features"), "outside_training_range_features")
    _count(q, "outside_training_range_count", len(outliers))
    expected_codes = set()
    if missing:
        expected_codes.add("partial_missingness")
    if set(quality.VITALS) <= missing:
        expected_codes.add("all_vitals_missing")
    if set(quality.LABS) <= missing:
        expected_codes.add("all_labs_missing")
    observed_tails = {}
    for entry in outliers:
        row = _mapping(entry, "empirical tail")
        feature = row.get("feature")
        _require(feature in engine.FEATURE_COLUMNS and feature not in missing
                 and feature not in observed_tails, "Invalid empirical tail feature.")
        value = _number(row.get("value"), "tail value")
        lo = _number(row.get("p01"), "p01")
        hi = _number(row.get("p99"), "p99")
        _require(0 <= lo <= hi and value >= 0, "Invalid empirical range.")
        direction = "below_training_p01" if value < lo else "above_training_p99" if value > hi else None
        _require(direction is not None and row.get("direction") == direction,
                 "Empirical tail direction mismatch.")
        code = f"{direction}:{feature}"
        expected_codes.add(code)
        observed_tails[feature] = value
    warnings = _list(q.get("warnings"), "data quality warnings")
    codes = []
    for entry in warnings:
        row = _mapping(entry, "quality warning")
        code = row.get("code")
        _require(isinstance(code, str) and isinstance(row.get("message"), str),
                 "Malformed quality warning.")
        codes.append(code)
        if code == "partial_missingness":
            _require(set(_list(row.get("features"), "warning features")) == missing,
                     "Missingness warning disagrees with inputs.")
        elif ":" in code:
            tail = next((x for x in outliers if f"{x['direction']}:{x['feature']}" == code), None)
            _require(tail is not None, "Unexpected empirical tail warning.")
            _same_record(row, tail)
    _require(len(codes) == len(set(codes)) and set(codes) == expected_codes,
             "Quality warning codes do not match evidence.")
    _require(status == ("accepted_with_warning" if warnings else "accepted"),
             "Quality status disagrees with warnings.")
    return observed_tails


def _verify_explanation(explanation, probability, predicted_class, missing, tails):
    ex = _mapping(explanation, "explanation")
    _same_record(ex, PROVENANCE)
    _same_record(ex, {
        "status": "verified", "method": "TreeSHAP", "feature_perturbation": "tree_path_dependent",
        "model_output": "positive_class_probability", "positive_class": 1,
        "predicted_class": predicted_class, "additivity_passed": True,
        "prediction_consistency_passed": True, "additivity_tolerance": xai.ADD_TOL,
    })
    _close(ex.get("mortality_probability"), probability, "SHAP probability")
    _close(ex.get("mortality_percentage"), round(probability*100,2), "SHAP display percentage")
    _count(ex, "original_feature_count", 11)
    _count(ex, "transformed_feature_count", 22)
    base = _number(ex.get("base_probability"), "SHAP baseline")
    _require(0 <= base <= 1, "SHAP baseline outside [0,1].")
    _close(ex.get("base_percentage"), base*100, "SHAP baseline percentage")
    rows = _list(ex.get("grouped_contributions"), "grouped contributions")
    details = _list(ex.get("detailed_contributions"), "detailed contributions")
    _require(len(rows) == 11 and len(details) == 22, "Incomplete SHAP evidence.")
    expected = {f"numeric__{k}": (k, "numerical") for k in engine.FEATURE_COLUMNS}
    expected.update({f"numeric__missingindicator_{k}": (k,"missing_indicator")
                     for k in engine.FEATURE_COLUMNS})
    components = {}
    for entry in details:
        row = _mapping(entry, "detailed contribution")
        name = row.get("transformed_feature")
        _require(name in expected and name not in components, "Unexpected or duplicate transformed feature.")
        feature, component = expected[name]
        _same_record(row, {"feature": feature, "component": component,
                           "is_missing": feature in missing})
        _number(row.get("transformed_value"), "transformed value")
        phi = _number(row.get("shap_value"), "detailed SHAP value")
        _close(row.get("contribution_pp"), phi*100, "detailed contribution pp")
        _same_record(row, {"direction": xai._direction(phi)})
        components[name] = phi
    grouped = {}
    raw = {}
    for entry in rows:
        row = _mapping(entry, "grouped contribution")
        k = row.get("feature")
        _require(k in engine.FEATURE_COLUMNS and k not in grouped, "Unexpected or duplicate grouped feature.")
        _same_record(row, {"is_missing": k in missing})
        _require("value" in row, "Raw feature value missing.")
        value = row["value"]
        _require((value is None) == (k in missing), "SHAP raw value missingness mismatch.")
        if value is not None:
            value = _number(value, "raw feature value")
        if k in tails:
            _close(value, tails[k], "SHAP and quality empirical-tail value")
        raw[k] = value
        numeric = components[f"numeric__{k}"]
        indicator = components[f"numeric__missingindicator_{k}"]
        _close(row.get("numerical_contribution"), numeric, "numerical contribution")
        _close(row.get("missing_indicator_contribution"), indicator, "missing indicator contribution")
        phi = _number(row.get("shap_value"), "grouped SHAP value")
        _close(phi, math.fsum((numeric, indicator)), "grouped component sum")
        _close(row.get("contribution_pp"), phi*100, "grouped contribution pp")
        _same_record(row, {"direction": xai._direction(phi)})
        grouped[k] = {
            "feature": k, "value": value, "is_missing": k in missing,
            "numerical_contribution": numeric, "missing_indicator_contribution": indicator,
            "shap_value": phi, "contribution_pp": phi*100, "direction": xai._direction(phi),
        }
    # Recheck structural validity of the original feature values, without inference.
    try:
        engine.validate_features(raw)
    except engine.PredictionInputError as exc:
        raise ReasoningIntegrityError("Invalid raw features in SHAP evidence.") from exc
    detailed_sum = math.fsum(components.values())
    grouped_sum = math.fsum(row["shap_value"] for row in grouped.values())
    _close(grouped_sum, detailed_sum, "grouped/detailed SHAP totals")
    reconstruction = math.fsum((base, grouped_sum))
    _close(reconstruction, probability, "SHAP reconstruction")
    _close(ex.get("reconstructed_probability"), reconstruction, "reported reconstruction")
    _close(ex.get("detailed_shap_sum"), detailed_sum, "reported detailed total")
    _close(ex.get("grouped_shap_sum"), grouped_sum, "reported grouped total")
    error = abs(reconstruction-probability)
    _close(ex.get("additivity_error"), error, "reported additivity error")
    _require(0 <= ex["additivity_error"] <= xai.ADD_TOL, "Reported additivity error outside tolerance.")
    # Re-rank from verified rows, not the incoming top-feature summaries.
    ranked = sorted(grouped.values(), key=lambda r: (-abs(r["shap_value"]), r["feature"]))
    return {
        "baseline_probability": base, "baseline_percentage": base*100,
        "reconstructed_probability": reconstruction, "additivity_error": error,
        "additivity_passed": True, "prediction_consistency_passed": True,
        "strongest_feature": ranked[0] if ranked[0]["shap_value"] != 0 else None,
        "top_increasing_features": [r for r in ranked if r["shap_value"] > 0][:5],
        "top_decreasing_features": [r for r in ranked if r["shap_value"] < 0][:5],
        "grouped_contributions": ranked,
    }


def _summarize(evidence):
    envelope = _mapping(evidence, "V3.1 evidence")
    _require(envelope.get("research_only") is True, "Missing research-only marker.")
    status = envelope.get("status")
    q = _mapping(envelope.get("data_quality"), "data_quality")
    _require(status == q.get("status"), "Envelope/quality status mismatch.")
    if status == "rejected":
        _same_record(envelope, {"prediction": None, "explanation": None,
                                "explanation_status": "not_performed"})
        _same_record(q, {"warnings": [], "reference_verified": False, "research_only": True})
        errors = _list(q.get("errors"), "rejection errors")
        _require(errors and all(isinstance(x,str) for x in errors), "Missing rejection reasons.")
        _require(q.get("input_mode") in ("manual","database"), "Unknown input mode.")
        return {"status": "rejected", "input_mode": q["input_mode"], "errors": list(errors),
                "mortality_probability": None, "predicted_class": None,
                "explanation_status": "not_performed", "supporting_evidence": [],
                "interpretation": "Input rejected by data-quality safeguards; no prediction or explanation was performed.",
                "research_only": True, "limitations": list(LIMITATIONS)}
    _require(status in ("accepted","accepted_with_warning"), "Unknown assessment status.")
    p = _mapping(envelope.get("prediction"), "prediction")
    probability, label, missing = _verify_prediction(p)
    tails = _verify_quality(q, status, missing)
    explanation_status = envelope.get("explanation_status")
    if explanation_status == "verified":
        attribution = _verify_explanation(envelope.get("explanation"), probability, label, missing, tails)
        _require(envelope.get("explanation_error") is None, "Verified explanation has an error.")
    elif explanation_status == "failed":
        _require(envelope.get("explanation") is None and
                 isinstance(envelope.get("explanation_error"), str) and
                 bool(envelope["explanation_error"]), "Malformed explanation failure.")
        attribution = None
    else:
        raise ReasoningIntegrityError("Accepted prediction must have verified or failed SHAP status.")

    distance_pp = abs(probability-engine.THRESHOLD)*100
    near = distance_pp <= NEAR_THRESHOLD_PP + 1e-12
    if probability == engine.THRESHOLD:
        relation = "equal_to_threshold"
        wording = "exactly at"
    elif label:
        relation = "above_threshold"
        wording = "above"
    else:
        relation = "below_threshold"
        wording = "below"
    interpretation = [
        f"The research model estimates in-hospital mortality probability at {probability*100:.2f}%, "
        f"{wording} the locked classification threshold of {engine.THRESHOLD*100:.2f}% (class {label}).",
        "The raw probability determines the class; percentages are rounded only for display.",
    ]
    if near:
        interpretation.append("The probability is within one percentage point of the threshold. "
                              "Earlier validation perturbation experiments found greater classification sensitivity near this boundary; "
                              "this is not an individual uncertainty estimate.")
    if missing:
        interpretation.append(f"{len(missing)} of 11 input features are missing; the fitted pipeline uses imputation and missingness indicators.")
    if tails:
        interpretation.append(f"{len(tails)} observed input(s) lie outside empirical training P01/P99 ranges; these are not clinical abnormalities.")
    codes = {w["code"] for w in q["warnings"]}
    if "all_vitals_missing" in codes or "all_labs_missing" in codes:
        interpretation.append("An entire measurement domain is missing. Prior removal experiments showed reduced discrimination under domain-wide missingness.")
    support = []
    if attribution is None:
        interpretation.append("SHAP explanation is unavailable. The verified prediction is retained, but feature attributions cannot be reported.")
    else:
        interpretation.append(f"Verified TreeSHAP contributions reconstruct the prediction from a background expectation of {attribution['baseline_percentage']:.2f}%.")
        for key, verb in (("top_increasing_features", "increases"), ("top_decreasing_features", "decreases")):
            for row in attribution[key]:
                observed = " (measurement missing; includes imputation/missingness effects)" if row["is_missing"] else ""
                support.append(f"{row['feature']}: {row['contribution_pp']:+.4f} pp{observed}; {verb} the model prediction relative to its baseline.")
        strongest = attribution["strongest_feature"]
        if strongest:
            interpretation.append(f"Largest absolute grouped contribution: {strongest['feature']} ({strongest['contribution_pp']:+.4f} percentage points).")
    interpretation.append("The model output and attributions do not establish a diagnosis, actual outcome or treatment recommendation.")
    return {
        **PROVENANCE, "status": "complete" if attribution is not None else "partial",
        "input_mode": q["input_mode"], "input_quality_status": status,
        "prediction_target": p["prediction_target"], "observation_window_hours": 24,
        "probability_method": "uncalibrated", "threshold_rule": engine.THRESHOLD_RULE,
        "mortality_probability": probability, "mortality_percentage": round(probability*100, 2),
        "predicted_class": label, "risk_status": p["risk_status"], "threshold_relation": relation,
        "threshold_distance_pp": distance_pp, "near_threshold": near,
        "near_threshold_band_pp": NEAR_THRESHOLD_PP,
        "observed_feature_count": 11-len(missing), "missing_count": len(missing),
        "missing_features": [k for k in engine.FEATURE_COLUMNS if k in missing],
        "completeness_fraction": q["completeness_fraction"],
        "quality_warnings": deepcopy(q["warnings"]),
        "outside_training_range_count": len(tails),
        "reference_run_id": q["reference_run_id"], "reference_csv_sha256": q["reference_csv_sha256"],
        "reference_metadata_sha256": q["reference_metadata_sha256"],
        "explanation_status": explanation_status, "attribution_summary": attribution,
        "supporting_evidence": support, "interpretation": " ".join(interpretation),
        "limitations": list(LIMITATIONS),
    }


def build_reasoning_summary_v3_1(evidence):
    """Validate an internal Phase 10.3 envelope; never rerun inference.

    Inconsistent evidence raises ReasoningIntegrityError. A genuine SHAP failure
    is distinguished from contradictory evidence and yields partial reasoning.
    """
    try:
        return _summarize(evidence)
    except ReasoningIntegrityError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ReasoningIntegrityError("Malformed V3.1 evidence.") from exc


def reasoning_agent_v3_1(state):
    """Future LangGraph node adapter; state must declare assessment_v3_1 and
    reasoning_summary (and error). No graph is modified in this phase.
    """
    if state.get("error"):
        return {"error": state["error"]}
    try:
        summary = build_reasoning_summary_v3_1(state.get("assessment_v3_1"))
    except ReasoningIntegrityError as exc:
        return {"error": f"V3.1 reasoning integrity failure: {exc}"}
    if summary["status"] == "rejected":
        return {"reasoning_summary": summary, "error": "Input rejected by data-quality safeguards."}
    return {"reasoning_summary": summary}


if __name__ == "__main__":
    print("MIMIC-IV V3.1 REASONING AGENT")
    print("Deterministic reasoning module available; no predictions performed.")
    print("Run: python -m app.agents.test_reasoning_agent_v3_1")
    print("Research use only.")
