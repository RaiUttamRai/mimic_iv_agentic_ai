import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from unittest.mock import patch

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.ml.test_predict_v3_1 import SYNTHETIC_A, SYNTHETIC_B, require
from app.agents import reasoning_agent_v3_1 as reasoning
from app.agents import report_agent_v3_1 as reporter
from app.agents.test_reasoning_agent_v3_1 import fixture

# Intentionally invented identifiers for database-format tests only.
STAY_ID = 123456789
SUBJECT_ID = 987654321


def build_without_inference(evidence, summary=None, **ids):
    if summary is None:
        summary = reasoning.build_reasoning_summary_v3_1(evidence)
    before = deepcopy((evidence, summary))
    with patch.object(engine, "get_predictor", side_effect=AssertionError("Report accessed model")):
        with patch.object(xai, "_get_tree_explainer", side_effect=AssertionError("Report accessed SHAP")):
            with patch.object(quality, "get_training_reference", side_effect=AssertionError("Report accessed reference")):
                report = reporter.build_report_v3_1(evidence, summary, **ids)
    require((evidence, summary) == before, "Report changed upstream evidence")
    require(json.loads(json.dumps(report, allow_nan=False)) == report, "Strict JSON round-trip failed")
    stamp = datetime.fromisoformat(report["generated_at"])
    require(stamp.utcoffset() == timezone.utc.utcoffset(stamp), "Report timestamp not UTC")
    require(report["report_schema_version"] == reporter.REPORT_SCHEMA_VERSION, "Wrong report schema")
    require(report["research_only"] is True and report["limitations"] and report["disclaimer"],
            "Missing research protections")
    require(report["validation"]["prediction_recomputed_by_report_agent"] is False
            and report["validation"]["explainability_recomputed_by_report_agent"] is False,
            "Redundant inference or explanation")
    return report


def check_complete(evidence, **ids):
    r = build_without_inference(evidence, **ids)
    p, ex, q = evidence["prediction"], evidence["explanation"], evidence["data_quality"]
    require(r["status"] == "complete" and r["feature_values_status"] == "available", "Not a complete report")
    require(r["mortality_assessment"]["mortality_probability"] == p["mortality_probability"], "Probability changed")
    require(r["mortality_assessment"]["predicted_class"] == p["predicted_class"], "Class changed")
    require(r["mortality_assessment"]["threshold"] == engine.THRESHOLD, "Threshold changed")
    require(r["model_information"]["model_sha256"] == engine.MODEL_SHA256, "Model provenance lost")
    require(r["model_information"]["configuration_sha256"] == engine.CONFIG_SHA256, "Configuration provenance lost")
    require(r["model_information"]["artifact_manifest_sha256"] == engine.ARTIFACT_MANIFEST_SHA256,
            "Manifest provenance lost")
    require(r["data_quality"]["reference_csv_sha256"] == q["reference_csv_sha256"], "Reference provenance lost")
    require(r["data_quality"]["warnings"] == q["warnings"], "Data quality warnings changed")
    attr = r["explainability"]
    require(attr["status"] == "verified" and attr["additivity_passed"]
            and attr["prediction_consistency_passed"], "Missing verified SHAP")
    require(len(attr["grouped_contributions"]) == 11 and len(attr["detailed_contributions"]) == 22,
            "Incomplete SHAP contributions")
    require(math.isclose(attr["baseline_probability"] +
                         math.fsum(row["shap_value"] for row in attr["grouped_contributions"]),
                         p["mortality_probability"], abs_tol=xai.ADD_TOL, rel_tol=0),
            "Report SHAP cannot reconstruct prediction")
    require({r["feature"]: r["value"] for r in ex["grouped_contributions"]} == r["clinical_features"],
            "Raw feature values changed")
    require(set(r["clinical_features"]) == set(engine.FEATURE_COLUMNS), "Wrong feature schema")
    require(r["reasoning"]["supporting_evidence"] ==
            reasoning.build_reasoning_summary_v3_1(evidence)["supporting_evidence"], "Reasoning changed")
    return r


def assert_partial(evidence):
    report = build_without_inference(evidence)
    require(report["status"] == "partial", "Failed explanation incorrectly classified")
    require(report["mortality_assessment"]["mortality_probability"] ==
            evidence["prediction"]["mortality_probability"], "Valid prediction lost")
    require(report["explainability"]["status"] == "failed", "SHAP failure not reported")
    require(report["explainability"]["baseline_probability"] is None
            and report["explainability"]["additivity_passed"] is None
            and report["explainability"]["grouped_contributions"] == []
            and report["explainability"]["detailed_contributions"] == []
            and report["clinical_features"] is None
            and report["feature_values_status"] == "unavailable",
            "Fabricated contribution or original values")
    require(report["reasoning"]["supporting_evidence"] == [], "Fabricated explanatory evidence")
    return report


def assert_rejected(evidence):
    r = build_without_inference(evidence)
    require(r["status"] == "rejected" and r["mortality_assessment"] is None
            and r["model_information"] is None and r["clinical_features"] is None,
            "Rejected input produced a prediction or model claim")
    require(r["data_quality"]["errors"] and r["data_quality"]["observed_feature_count"] is None,
            "Rejection diagnostics missing")
    require(r["explainability"]["status"] == "not_performed"
            and r["explainability"]["baseline_probability"] is None
            and r["explainability"]["grouped_contributions"] == [],
            "Rejected input contains explanation values")
    return r


def test_integrity_failures(valid):
    summary = reasoning.build_reasoning_summary_v3_1(valid)
    mutations = [
        ("stale_reasoning_probability", lambda e,s: s.update(mortality_probability=.9)),
        ("stale_reasoning_class", lambda e,s: s.update(predicted_class=1-s["predicted_class"])),
        ("changed_interpretation", lambda e,s: s.update(interpretation="unverified interpretation")),
        ("removed_limitations", lambda e,s: s.update(limitations=[])),
        ("changed_supporting_evidence", lambda e,s: s.update(supporting_evidence=["invented contribution"])),
        ("wrong_reasoning_provenance", lambda e,s: s.update(model_sha256="0"*64)),
        ("missing_research_only", lambda e,s: s.update(research_only=False)),
        ("changed_prediction_threshold", lambda e,s: e["prediction"].update(threshold=.185)),
        ("changed_model_fingerprint", lambda e,s: e["prediction"].update(model_sha256="0"*64)),
        ("changed_shap_baseline", lambda e,s: e["explanation"].update(base_probability=.7)),
        ("missing_detailed_contribution", lambda e,s: e["explanation"]["detailed_contributions"].pop()),
        ("changed_quality_count", lambda e,s: e["data_quality"].update(missing_count=11)),
        ("nonfinite_probability", lambda e,s: e["prediction"].update(mortality_probability=float("inf"))),
        ("malformed_reasoning_status", lambda e,s: s.update(status="rejected")),
    ]
    for label, alter in mutations:
        e, s = deepcopy((valid, summary))
        alter(e,s)
        try:
            reporter.build_report_v3_1(e,s)
        except reporter.ReportIntegrityError:
            pass
        else:
            raise AssertionError(f"Invalid evidence produced report: {label}")
        state = reporter.report_agent_v3_1({"assessment_v3_1": e, "reasoning_summary": s})
        require(state.get("error") and "final_report" not in state, "Graph adapter did not fail closed")
        print(label + ": PASSED")
    print(f"Contradictory report inputs rejected: {len(mutations)}/{len(mutations)}")


def test_identifiers(a, db):
    manual_summary = reasoning.build_reasoning_summary_v3_1(a)
    db_summary = reasoning.build_reasoning_summary_v3_1(db)
    cases = [
        (a, manual_summary, {"stay_id":STAY_ID}),
        (a, manual_summary, {"subject_id":SUBJECT_ID}),
        (db, db_summary, {}),
        (db, db_summary, {"stay_id":STAY_ID}),
        (db, db_summary, {"stay_id":True,"subject_id":SUBJECT_ID}),
        (db, db_summary, {"stay_id":str(STAY_ID),"subject_id":SUBJECT_ID}),
        (db, db_summary, {"stay_id":0,"subject_id":SUBJECT_ID}),
        (db, db_summary, {"stay_id":STAY_ID,"subject_id":-1}),
    ]
    for e,s,ids in cases:
        try:
            reporter.build_report_v3_1(e,s,**ids)
        except reporter.ReportIntegrityError:
            pass
        else:
            raise AssertionError("Invalid identifier accepted")
    print(f"Identifier validation: {len(cases)}/{len(cases)} rejected")


def fixture_tests():
    a = fixture(SYNTHETIC_A,.0413107121)
    b = fixture(SYNTHETIC_B,.7287023411)
    for label,e in (("A",a),("B",b)):
        r = check_complete(e)
        require(r["patient_information"] == {"stay_id":None,"subject_id":None}, "Manual identifiers invented")
        print(f"Fixture {label}: complete report and JSON round-trip PASSED")
    partial_input = fixture({**SYNTHETIC_A,"lactate_mean":None},.0222652413)
    p = check_complete(partial_input)
    require(p["clinical_features"]["lactate_mean"] is None and p["data_quality"]["missing_count"] == 1,
            "Missing value was replaced or count lost")
    missing_vitals = fixture({**SYNTHETIC_A,**dict.fromkeys(quality.VITALS)},.1589044041)
    r = check_complete(missing_vitals)
    require(r["data_quality"]["observed_vital_feature_count"] == 0 and
            "all_vitals_missing" in {w["code"] for w in r["data_quality"]["warnings"]}, "Missing domain lost")
    tail = check_complete(fixture({**SYNTHETIC_A,"lactate_mean":10.},.12))
    require(tail["data_quality"]["outside_training_range_count"] == 1, "Tail lost")
    print("Missing values, missing domain and empirical warning preservation: PASSED")
    t = engine.THRESHOLD
    for raw, cls, relation in [(math.nextafter(t,0),0,"below_threshold"),
                               (t,1,"equal_to_threshold"),(math.nextafter(t,1),1,"above_threshold")]:
        ra = check_complete(fixture(SYNTHETIC_A,raw))["mortality_assessment"]
        require(ra["mortality_probability"] == raw and ra["predicted_class"] == cls
                and ra["near_threshold"] is True and ra["threshold_relation"] == relation,
                "Exact boundary lost in report")
    print("Full-precision probability and exact threshold boundaries: PASSED")

    fail = deepcopy(a)
    fail.update(explanation=None,explanation_status="failed",explanation_error="synthetic SHAP failure")
    assert_partial(fail)
    rejected = fixture({**SYNTHETIC_A,"spo2_mean":150},.1)
    assert_rejected(rejected)
    print("Partial and rejected report behavior: PASSED")

    db = fixture({**SYNTHETIC_A,"lactate_mean":float("nan")},.0222652413,input_mode="database")
    d = check_complete(db,stay_id=STAY_ID,subject_id=SUBJECT_ID)
    require(d["patient_information"] == {"stay_id":STAY_ID,"subject_id":SUBJECT_ID}, "Database IDs lost")
    for key in ("mortality_assessment","clinical_features","explainability"):
        require(d[key] == p[key], f"Database-format parity failed: {key}")
    print("Synthetic database-format normalization parity: PASSED")
    test_identifiers(a,db)
    summary = reasoning.build_reasoning_summary_v3_1(a)
    state = {"assessment_v3_1":a,"reasoning_summary":summary,"input_mode":"manual"}
    out = reporter.report_agent_v3_1(state)
    require(out.get("final_report",{}).get("status") == "complete", "Graph adapter failed")
    require(reporter.report_agent_v3_1({**state,"error":"upstream failure"}) ==
            {"error":"upstream failure"}, "Earlier error not preserved")
    mismatch = reporter.report_agent_v3_1({**state,"input_mode":"database"})
    require(mismatch.get("error") and "final_report" not in mismatch, "Routing mismatch accepted")
    denied = reporter.report_agent_v3_1({
        "assessment_v3_1":rejected,"reasoning_summary":reasoning.build_reasoning_summary_v3_1(rejected)})
    require(denied.get("error") and "final_report" not in denied, "Rejected path produced graph report")
    print("Future graph adapter and fail-closed routing: PASSED")

    # Output is detached; modifying it cannot mutate upstream results.
    clean = deepcopy(a)
    output = check_complete(a)
    output["explainability"]["grouped_contributions"][0]["shap_value"] = 999
    output["reasoning"]["supporting_evidence"].clear()
    require(a == clean, "Report mutation affected upstream evidence")
    print("Detached output / no upstream mutation: PASSED")
    test_integrity_failures(a)


def integration_tests():
    print("\nACTUAL LOCKED MODEL + SHAP + REASONING + REPORT")
    print("="*60)
    partial = {**SYNTHETIC_A,"lactate_mean":None}
    for label,payload in (
        ("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
        ("Missing lactate",partial),("All vitals missing",{**SYNTHETIC_A,**dict.fromkeys(quality.VITALS)}),
    ):
        r = check_complete(xai.predict_and_explain_v3_1(payload))
        m = r["mortality_assessment"]
        print(f"{label}: PASSED | status={r['status']} | p={m['mortality_probability']:.10f} "
              f"| class={m['predicted_class']} | warnings={r['data_quality']['warning_count']}")
        if label == "Synthetic B":
            preview = {
                "report_title":r["report_title"], "report_schema_version":r["report_schema_version"],
                "status":r["status"], "research_only":r["research_only"],
                "model_information":r["model_information"],
                "mortality_assessment":m,
                "strongest_feature":r["explainability"]["strongest_feature"],
                "reasoning":r["reasoning"], "disclaimer":r["disclaimer"],
            }
            print("SYNTHETIC REPORT PREVIEW")
            print(json.dumps(preview,indent=2,allow_nan=False))
    manual = check_complete(xai.predict_and_explain_v3_1(partial))
    db_e = xai.predict_and_explain_v3_1({**partial,"lactate_mean":float("nan")},input_mode="database")
    db = check_complete(db_e,stay_id=STAY_ID,subject_id=SUBJECT_ID)
    require(math.isclose(manual["mortality_assessment"]["mortality_probability"],
                         db["mortality_assessment"]["mortality_probability"], rel_tol=0,abs_tol=xai.ADD_TOL),
            "Database-format probability parity failed")
    require(manual["mortality_assessment"]["predicted_class"] == db["mortality_assessment"]["predicted_class"]
            and manual["clinical_features"] == db["clinical_features"], "Database-format report parity failed")
    a = {r["feature"]:r["shap_value"] for r in manual["explainability"]["grouped_contributions"]}
    b = {r["feature"]:r["shap_value"] for r in db["explainability"]["grouped_contributions"]}
    require(a.keys() == b.keys() and all(math.isclose(a[k],b[k],abs_tol=xai.ADD_TOL,rel_tol=0) for k in a),
            "Database-format SHAP parity failed")
    print("Actual pipeline manual/database-format report parity: PASSED")
    with patch.object(xai,"_positive_class_values",side_effect=xai.ExplanationError("synthetic SHAP failure")):
        assert_partial(xai.predict_and_explain_v3_1(SYNTHETIC_A))
    assert_rejected(xai.predict_and_explain_v3_1({**SYNTHETIC_A,"spo2_mean":150}))
    print("Actual upstream SHAP failure and input rejection routes: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-only",action="store_true")
    args = parser.parse_args()
    print("\nMIMIC-IV V3.1 ENHANCED REPORT AGENT TEST")
    print("="*60)
    fixture_tests()
    if args.fixtures_only:
        print("\nALL OFFLINE REPORT FIXTURE TESTS PASSED")
        print("Actual model/SHAP integration NOT run.")
    else:
        integration_tests()
        print("\nALL V3.1 ENHANCED REPORT AGENT TESTS PASSED")
    print("Synthetic inputs only. No database calls, held-out predictions, model changes or patient reports saved.")
    print("Research use only.")


if __name__ == "__main__":
    main()
