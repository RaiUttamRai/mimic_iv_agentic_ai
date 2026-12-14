from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
import json

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.agents import reasoning_agent_v3_1 as reasoning

REPORT_SCHEMA_VERSION = "3.1.0"
REPORT_TITLE = "ICU Mortality Assessment — Research Report"
DISCLAIMER = (
    "Research use only. Not validated for clinical deployment or clinical decision-making. "
    "Model probabilities, classifications, empirical reference warnings and SHAP "
    "attributions are not diagnoses, individual outcome guarantees or treatment recommendations."
)


class ReportIntegrityError(ValueError):
    """Report cannot be assembled from malformed or inconsistent evidence."""


def _require(condition, message):
    if not condition:
        raise ReportIntegrityError(message)


def _canonical_json(value):
    """Strict JSON serialization; rejects NaN/Infinity and unsupported objects."""
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=True,
                      separators=(",", ":"))


def _select(record, keys):
    return {k: deepcopy(record[k]) for k in keys}


def _patient_information(mode, status, stay_id, subject_id):
    if mode == "manual":
        _require(stay_id is None and subject_id is None,
                 "Manual input must not carry database identifiers.")
    else:
        _require(mode == "database", "Unknown input mode.")
        # Rejected inputs may fail before a database stay can be identified.
        if not (status == "rejected" and stay_id is None and subject_id is None):
            for name, value in (("stay_id", stay_id), ("subject_id", subject_id)):
                _require(type(value) is int and 0 < value <= 2**63-1,
                         f"Database {name} must be a positive integer.")
    return {"stay_id": stay_id, "subject_id": subject_id}


def _quality_section(q, summary):
    warnings = [
        {k: deepcopy(row[k]) for k in
         ("code", "message", "features", "feature", "direction", "value", "p01", "p99")
         if k in row}
        for row in q["warnings"]
    ]
    section = {
        "status": q["status"],
        "input_mode": q["input_mode"],
        "reference_verified": q["reference_verified"],
        "errors": deepcopy(q["errors"]),
        "warnings": warnings,
        "warning_count": len(warnings),
        "reference_limitations": quality.REFERENCE_LIMITATION,
    }
    if summary["status"] == "rejected":
        section.update({
            "feature_count": 11,
            "observed_feature_count": None, "missing_count": None,
            "missing_features": None, "completeness_fraction": None,
            "observed_vital_feature_count": None, "observed_lab_feature_count": None,
            "outside_training_range_count": None, "outside_training_range_features": None,
            "reference_run_id": None, "reference_csv_sha256": None,
            "reference_metadata_sha256": None,
        })
    else:
        section.update(_select(summary, (
            "observed_feature_count", "missing_count", "missing_features",
            "completeness_fraction", "outside_training_range_count",
            "reference_run_id", "reference_csv_sha256", "reference_metadata_sha256",
        )))
        section.update(_select(q, ("feature_count", "observed_vital_feature_count",
                                   "observed_lab_feature_count")))
        section["outside_training_range_features"] = [
            _select(row, ("feature", "direction", "value", "p01", "p99"))
            for row in q["outside_training_range_features"]
        ]
    return section


def _explainability_section(evidence, summary):
    status = summary["explanation_status"]
    result = {
        "status": status, "method": None, "model_output": None,
        "original_feature_count": None, "transformed_feature_count": None,
        "baseline_probability": None, "baseline_percentage": None,
        "reconstructed_probability": None, "additivity_error": None,
        "additivity_tolerance": None, "additivity_passed": None,
        "prediction_consistency_passed": None, "strongest_feature": None,
        "top_increasing_features": [], "top_decreasing_features": [],
        "grouped_contributions": [], "detailed_contributions": [],
        "feature_perturbation": None, "background": None, "positive_class": None,
        "mortality_probability": None, "limitation": xai.LIMITATION,
    }
    if status != "verified":
        # No numeric attribution, including fake zero contributions or baseline.
        result["message"] = (
            "Explanation unavailable; valid model prediction retained."
            if status == "failed" else
            "Explanation not performed because input was rejected."
        )
        return result
    ex = evidence["explanation"]
    result.update(deepcopy(summary["attribution_summary"]))
    result.update({
        "method": "TreeSHAP", "model_output": "positive_class_probability",
        "feature_perturbation": "tree_path_dependent", "positive_class": 1,
        "background": "fitted tree path sample weights; no external background records",
        "original_feature_count": 11, "transformed_feature_count": 22,
        "mortality_probability": summary["mortality_probability"],
        "additivity_tolerance": xai.ADD_TOL,
        "message": "Grouped and detailed contributions checked against the model probability.",
    })
    # Only explicitly validated columns are exposed. Do not forward unverified rankings.
    result["detailed_contributions"] = [
        _select(row, ("transformed_feature", "feature", "component",
                      "transformed_value", "shap_value", "contribution_pp",
                      "direction", "is_missing"))
        for row in sorted(ex["detailed_contributions"], key=lambda r: r["transformed_feature"])
    ]
    return result


def _build(evidence, reasoning_summary, stay_id, subject_id):
    _require(isinstance(evidence, Mapping) and isinstance(reasoning_summary, Mapping),
             "Assessment and reasoning summary must be mappings.")
    # Recreate deterministic reasoning from the same envelope without inference.
    # Strict comparison detects stale, missing or changed fields including prose.
    checked = reasoning.build_reasoning_summary_v3_1(evidence)
    _require(_canonical_json(dict(reasoning_summary)) == _canonical_json(checked),
             "Reasoning summary does not match the supplied assessment.")
    status = checked["status"]
    mode = checked["input_mode"]
    patient = _patient_information(mode, status, stay_id, subject_id)
    q = evidence["data_quality"]

    report = {
        "report_title": REPORT_TITLE,
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "research_only": True,
        "input_mode": mode,
        "patient_information": patient,
        "model_information": None,
        "clinical_features": None,
        "feature_values_status": "not_performed" if status == "rejected" else "unavailable",
        "data_quality": _quality_section(q, checked),
        "mortality_assessment": None,
        "explainability": _explainability_section(evidence, checked),
        "reasoning": {
            "status": status,
            "interpretation": checked["interpretation"],
            "supporting_evidence": deepcopy(checked["supporting_evidence"]),
        },
        "limitations": deepcopy(checked["limitations"]),
        "disclaimer": DISCLAIMER,
        "validation": {
            "internal_evidence_consistency": "passed",
            "reasoning_consistency": "passed",
            "prediction_performed_upstream": status != "rejected",
            "prediction_recomputed_by_report_agent": False,
            "explainability_recomputed_by_report_agent": False,
            "clinical_validation": False,
            "identifier_linkage_verified_by_report_agent": False,
        },
    }
    if status != "rejected":
        report["model_information"] = _select(checked, (
            "model_version", "experiment_id", "model_sha256", "configuration_sha256",
            "artifact_manifest_sha256", "prediction_target", "observation_window_hours",
            "probability_method", "threshold_rule",
        ))
        report["model_information"]["threshold"] = checked["threshold"]
        report["model_information"]["threshold_strategy"] = "maximum_f2"
        report["mortality_assessment"] = _select(checked, (
            "mortality_probability", "mortality_percentage", "predicted_class",
            "threshold", "threshold_rule", "risk_status", "threshold_relation",
            "threshold_distance_pp", "near_threshold", "near_threshold_band_pp",
        ))
        report["mortality_assessment"]["threshold_percentage"] = checked["threshold"]*100
        if checked["explanation_status"] == "verified":
            raw = {row["feature"]: row["value"]
                   for row in checked["attribution_summary"]["grouped_contributions"]}
            report["clinical_features"] = {k: raw[k] for k in engine.FEATURE_COLUMNS}
            report["feature_values_status"] = "available"
        else:
            # Phase 10.3 failure envelope does not contain all normalized values.
            # Never fill a report with inferred or fabricated raw measurements.
            report["limitations"].append(
                "Complete original feature values are unavailable in the failed explanation envelope."
            )
    # Verify API compatibility now, not at the eventual FastAPI response boundary.
    # JSON round-trip also provides a detached copy of all report sections.
    return json.loads(_canonical_json(report))


def build_report_v3_1(evidence, reasoning_summary, *, stay_id=None, subject_id=None):
    """Build a complete, partial, or rejection-diagnostic research report.

    Identifiers are trusted internal routing metadata, not features. The caller
    must establish database row linkage. Only synthetic IDs are used in tests.
    The report is returned in memory; this function never saves patient data.
    """
    try:
        return _build(evidence, reasoning_summary, stay_id, subject_id)
    except ReportIntegrityError:
        raise
    except (reasoning.ReasoningIntegrityError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ReportIntegrityError(f"Invalid V3.1 report evidence: {exc}") from exc


def report_agent_v3_1(state):
    """Future LangGraph node. Requires assessment_v3_1, reasoning_summary,
    final_report and error channels. Existing errors stop report generation.
    A rejected assessment is a diagnostic, not a successful graph report.
    """
    if state.get("error"):
        return {"error": state["error"]}
    try:
        report = build_report_v3_1(
            state.get("assessment_v3_1"), state.get("reasoning_summary"),
            stay_id=state.get("stay_id"), subject_id=state.get("subject_id"),
        )
        if state.get("input_mode") is not None:
            _require(state["input_mode"] == report["input_mode"], "Graph input mode mismatch.")
        if report["status"] == "rejected":
            return {"error": "Input rejected; assessment report not issued."}
    except ReportIntegrityError as exc:
        return {"error": f"V3.1 report integrity failure: {exc}"}
    return {"final_report": report}


if __name__ == "__main__":
    print("MIMIC-IV V3.1 ENHANCED REPORT AGENT")
    print(f"Research report schema: {REPORT_SCHEMA_VERSION}")
    print("Module available. No predictions performed or patient reports saved.")
    print("Run: python -m app.agents.test_report_agent_v3_1")
