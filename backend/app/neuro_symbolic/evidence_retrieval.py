import math
from collections.abc import Mapping

from .config import (ADD_TOL, EVIDENCE_SCHEMA_VERSION, FEATURES, FEATURE_UNITS,
                     LABS, MODEL_IDENTITY, REFERENCE_IDENTITY,
                     REPORT_SCHEMA_VERSION, THRESHOLD, VITALS)
from .schemas import EvidenceIntegrityError, EvidencePacket, canonical_json

LIMITATIONS = [
    "Research use only; not validated for clinical decisions.",
    "The probability is the locked uncalibrated model estimate, not an observed outcome.",
    "TreeSHAP contributions describe model behavior, not causal effects.",
    "Missing inputs are explicitly absent; imputation effects are not observations.",
    "P01/P99 are empirical training reference quantiles, not clinical normal ranges.",
    "The 24-hour window and units are declared upstream feature definitions; "
    "this packet does not independently verify event-level timing or units.",
    "Do not infer diagnoses, treatments, outcomes, or unsupported clinical claims.",
]


def _require(condition, message):
    if not condition:
        raise EvidenceIntegrityError(message)


def _map(obj):
    _require(isinstance(obj, Mapping), "Expected structured evidence.")
    return obj


def _list(obj):
    _require(isinstance(obj, list), "Expected evidence list.")
    return obj


def _num(value):
    _require(type(value) in (int, float), "Expected numeric evidence.")
    result = float(value)
    _require(math.isfinite(result), "Non-finite evidence.")
    return result


def _close(a, b, label, tol=ADD_TOL):
    _require(math.isclose(_num(a), _num(b), abs_tol=tol, rel_tol=0), label)


def _same(obj, expected):
    for key, value in expected.items():
        _require(key in obj and obj[key] == value
                 and (type(value) is not bool or obj[key] is value)
                 and (type(value) is not int or type(obj[key]) is int),
                 "Evidence mismatch: " + key)


def _direction(phi):
    return ("increases_prediction" if phi > 0 else
            "decreases_prediction" if phi < 0 else "no_change")


def _build(result):
    result = _map(result)
    _require(result.get("workflow_status") == "complete" and not result.get("error"),
             "Only complete verified workflow results are eligible.")
    report = _map(result["final_report"])
    mode = report.get("input_mode")
    _require(mode == "manual", "Only manual input is enabled in this phase.")
    _require(result.get("input_mode") == mode, "Input mode mismatch.")
    _same(report, {"status": "complete", "research_only": True,
                   "report_schema_version": REPORT_SCHEMA_VERSION,
                   "feature_values_status": "available"})
    _same(_map(report["patient_information"]), {"stay_id": None, "subject_id": None})
    _same(_map(report["validation"]), {"internal_evidence_consistency": "passed",
                  "reasoning_consistency": "passed", "prediction_performed_upstream": True,
                  "prediction_recomputed_by_report_agent": False,
                  "explainability_recomputed_by_report_agent": False})
    model = _map(report["model_information"])
    _same(model, MODEL_IDENTITY)
    pred = _map(report["mortality_assessment"])
    p = _num(pred["mortality_probability"])
    _require(0 <= p <= 1, "Probability outside unit interval.")
    klass = int(p >= THRESHOLD)
    _same(pred, {"threshold": THRESHOLD, "threshold_rule": MODEL_IDENTITY["threshold_rule"],
                 "predicted_class": klass,
                 "risk_status": "at_or_above_threshold" if klass else "below_threshold"})
    _close(pred["mortality_percentage"], round(p*100, 2), "Display probability mismatch.")
    _close(pred["threshold_percentage"], THRESHOLD*100, "Display threshold mismatch.")

    raw = _map(report["clinical_features"])
    _require(set(raw) == set(FEATURES), "Wrong original feature schema.")
    features = {k: None if raw[k] is None else _num(raw[k]) for k in FEATURES}
    _require(all(v is None or 0 <= v <= 1e12 for v in features.values()),
             "Feature outside structural numeric domain.")
    _require(features["spo2_mean"] is None or features["spo2_mean"] <= 100,
             "Invalid SpO2 percentage.")
    hr = [features[k] for k in ("heart_rate_min", "heart_rate_mean", "heart_rate_max")
          if features[k] is not None]
    _require(hr == sorted(hr), "Inconsistent heart-rate ordering.")
    missing = [k for k in FEATURES if features[k] is None]
    _require(len(missing) < len(FEATURES), "All measurements unavailable.")

    q = _map(report["data_quality"])
    _same(q, REFERENCE_IDENTITY)
    _same(q, {"reference_verified": True, "input_mode": mode, "errors": [],
              "feature_count": 11, "missing_count": len(missing),
              "observed_feature_count": 11-len(missing),
              "observed_vital_feature_count": sum(features[k] is not None for k in VITALS),
              "observed_lab_feature_count": sum(features[k] is not None for k in LABS)})
    _require(sorted(_list(q["missing_features"])) == sorted(missing), "Missingness mismatch.")
    _close(q["completeness_fraction"], (11-len(missing))/11, "Completeness mismatch.")
    expected_warnings = {}
    if missing:
        expected_warnings["partial_missingness"] = {"features": missing}
    if all(k in missing for k in VITALS):
        expected_warnings["all_vitals_missing"] = {}
    if all(k in missing for k in LABS):
        expected_warnings["all_labs_missing"] = {}
    tails = _list(q["outside_training_range_features"])
    _same(q, {"outside_training_range_count": len(tails)})
    seen_tails = set()
    for item in tails:
        item = _map(item)
        feature = item["feature"]
        _require(feature in FEATURES and feature not in missing and feature not in seen_tails,
                 "Invalid empirical-tail feature.")
        seen_tails.add(feature)
        value, lo, hi = (_num(item[k]) for k in ("value", "p01", "p99"))
        _close(value, features[feature], "Empirical-tail value mismatch.")
        _require(0 <= lo <= hi, "Invalid empirical reference.")
        direction = ("below_training_p01" if value < lo else
                     "above_training_p99" if value > hi else "")
        _require(direction and item.get("direction") == direction, "Invalid empirical-tail direction.")
        expected_warnings[f"{direction}:{feature}"] = {
            "feature": feature, "direction": direction, "value": value, "p01": lo, "p99": hi,
        }
    warnings = _list(q["warnings"])
    _same(q, {"warning_count": len(warnings),
              "status": "accepted_with_warning" if warnings else "accepted"})
    seen_codes = set()
    for warning in warnings:
        warning = _map(warning)
        code = warning["code"]
        _require(code in expected_warnings and code not in seen_codes, "Unexpected quality warning.")
        expected = expected_warnings[code]
        if code == "partial_missingness":
            _require(sorted(_list(warning["features"])) == sorted(missing), "Warning missingness mismatch.")
        else:
            _same(warning, expected)
        seen_codes.add(code)
    _require(seen_codes == set(expected_warnings), "Missing quality warning.")

    ex = _map(report["explainability"])
    _same(ex, {"status": "verified", "method": "TreeSHAP",
               "model_output": "positive_class_probability", "positive_class": 1,
               "original_feature_count": 11, "transformed_feature_count": 22,
               "additivity_passed": True, "prediction_consistency_passed": True,
               "additivity_tolerance": ADD_TOL})
    _close(ex["mortality_probability"], p, "SHAP probability mismatch.")
    baseline = _num(ex["baseline_probability"])
    _require(0 <= baseline <= 1, "Invalid SHAP baseline.")
    _close(ex["baseline_percentage"], baseline*100, "SHAP baseline percentage mismatch.")
    details = _list(ex["detailed_contributions"])
    expected_names = {f"numeric__{k}": (k, "numerical") for k in FEATURES}
    expected_names.update({f"numeric__missingindicator_{k}": (k, "missing_indicator") for k in FEATURES})
    components = {}
    for row in details:
        row = _map(row)
        name = row["transformed_feature"]
        _require(name in expected_names and name not in components, "Unexpected or duplicated transformed term.")
        feature, component = expected_names[name]
        phi = _num(row["shap_value"])
        _same(row, {"feature": feature, "component": component,
                    "is_missing": feature in missing, "direction": _direction(phi)})
        _num(row["transformed_value"])
        _close(row["contribution_pp"], phi*100, "Detailed SHAP percentage-point mismatch.")
        components[name] = phi
    _require(set(components) == set(expected_names), "Missing detailed SHAP term.")

    grouped = {}
    for row in _list(ex["grouped_contributions"]):
        row = _map(row)
        feature = row["feature"]
        _require(feature in FEATURES and feature not in grouped, "Unexpected or duplicate grouped feature.")
        phi = _num(row["shap_value"])
        _same(row, {"is_missing": feature in missing, "direction": _direction(phi)})
        if feature in missing:
            _require(row["value"] is None, "Absent measurement represented as observed.")
        else:
            _close(row["value"], features[feature], "Grouped feature value mismatch.")
        numerical = components[f"numeric__{feature}"]
        indicator = components[f"numeric__missingindicator_{feature}"]
        _close(row["numerical_contribution"], numerical, "Numerical term mismatch.")
        _close(row["missing_indicator_contribution"], indicator, "Missing indicator term mismatch.")
        _close(phi, math.fsum((numerical, indicator)), "Grouped component sum mismatch.")
        _close(row["contribution_pp"], phi*100, "SHAP percentage-point mismatch.")
        grouped[feature] = phi
    _require(set(grouped) == set(FEATURES), "Missing grouped SHAP feature.")
    reconstruction = math.fsum((baseline, *grouped.values()))
    _close(reconstruction, p, "Grouped SHAP reconstruction mismatch.")
    _close(ex["reconstructed_probability"], p, "Reported SHAP reconstruction mismatch.")
    error = _num(ex["additivity_error"])
    _require(0 <= error <= ADD_TOL, "SHAP additivity error outside tolerance.")

    # Stable IDs given identical input evidence, independent of SHAP ranking.
    facts = []
    def fact(kind, value, **fields):
        facts.append({"evidence_id": f"E{len(facts)+1:03d}",
                      "kind": kind, "value": value, **fields})

    fact("mortality_probability", p, unit="probability", display_percentage=round(p*100, 2))
    fact("decision_threshold", THRESHOLD, unit="probability",
         display_percentage=round(THRESHOLD*100, 2))
    fact("predicted_class", klass, unit="class", rule=MODEL_IDENTITY["threshold_rule"])
    fact("shap_baseline", baseline, unit="probability", display_percentage=round(baseline*100, 2))
    fact("missing_feature_count", len(missing), unit="count", features=missing)
    fact("observation_window", 24, unit="hours", basis="declared_feature_definition")
    for feature in FEATURES:
        fact("feature_measurement", features[feature], feature=feature,
             unit=FEATURE_UNITS[feature], unit_basis="expected_training_unit",
             is_missing=feature in missing)
    for feature in FEATURES:
        phi = grouped[feature]
        fact("shap_contribution", phi*100, feature=feature, unit="percentage_points",
             shap_probability_units=phi, direction=_direction(phi),
             is_missing=feature in missing)
    for code in sorted(expected_warnings):
        detail = dict(expected_warnings[code])
        if "value" in detail:
            detail["measurement_value"] = detail.pop("value")
        fact("data_quality_warning", code, **detail)

    packet = {
        "schema_version": EVIDENCE_SCHEMA_VERSION, "research_only": True,
        "source": "verified_v3_1_report", "input_mode": mode,
        "provenance": {"model": dict(MODEL_IDENTITY), "reference": dict(REFERENCE_IDENTITY),
                       "timing_basis": "declared first-24-hour summary; no event-level replay",
                       "units_basis": "documented expected training units"},
        "facts": facts, "limitations": LIMITATIONS,
    }
    return EvidencePacket(canonical_json(packet))


def build_evidence_packet(workflow_result):
    """Only call on a trusted graph return value. Fail closed if inconsistent."""
    try:
        return _build(workflow_result)
    except EvidenceIntegrityError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EvidenceIntegrityError("Malformed V3.1 evidence; no packet issued.") from exc


def retrieve_manual_evidence(features):
    """Invoke existing graph once. No DB or held-out case selection in this phase."""
    from app.agents.graph_v3_1 import mortality_graph_v3_1
    if not isinstance(features, dict):
        raise EvidenceIntegrityError("Manual features must be a dictionary.")
    result = mortality_graph_v3_1.invoke({"manual_features": features})
    return build_evidence_packet(result)
