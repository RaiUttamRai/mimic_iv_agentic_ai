import argparse
from copy import deepcopy
import json
import math
from unittest.mock import patch

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.ml.test_predict_v3_1 import SYNTHETIC_A, SYNTHETIC_B, require
from app.agents import reasoning_agent_v3_1 as reasoning


def fixture(payload, probability, input_mode="manual"):
    """Construct mathematical evidence for unit tests, not an actual inference."""
    ranges = {
        k: quality.ReferenceRange(0, 1, 100 if k == "spo2_mean" else 1000, 100)
        for k in engine.FEATURE_COLUMNS
    }
    ranges["lactate_mean"] = quality.ReferenceRange(.6, 1.8, 8.66364, 100)
    reference = quality.ReferenceArtifact(ranges, reasoning.REFERENCE_CSV_SHA256,
                                         quality.REFERENCE_METADATA_SHA256, quality.REFERENCE_RUN_ID)
    with patch.object(quality, "get_training_reference", return_value=reference):
        normalized, report = quality._assess(payload, input_mode)
    if normalized is None:
        return {"status": "rejected", "prediction": None, "data_quality": report,
                "explanation": None, "explanation_status": "not_performed", "research_only": True}
    missing = report["missing_features"]
    predicted_class = int(probability >= engine.THRESHOLD)
    prediction = {
        **reasoning.PROVENANCE,
        "status": "accepted_with_warning" if missing else "accepted",
        "prediction_target": "In-hospital mortality", "observation_window_hours": 24,
        "probability_method": "uncalibrated", "threshold_rule": engine.THRESHOLD_RULE,
        "mortality_probability": probability, "mortality_percentage": round(probability*100,2),
        "predicted_class": predicted_class,
        "risk_status": "at_or_above_threshold" if predicted_class else "below_threshold",
        "absolute_threshold_distance": abs(probability-engine.THRESHOLD),
        "feature_count": 11, "observed_feature_count": 11-len(missing),
        "missing_count": len(missing), "missing_features": missing,
        "warnings": ["partial_missingness"] if missing else [],
    }
    names = [f"numeric__{k}" for k in engine.FEATURE_COLUMNS]
    names += [f"numeric__missingindicator_{k}" for k in engine.FEATURE_COLUMNS]
    base = .10951432937679252
    terms = [0.0]*22
    terms[6] = .02
    terms[4] = probability-base-.02
    if "lactate_mean" in missing:
        terms[17] = -.01
        terms[4] += .01
    ex = xai._build_explanation(normalized=normalized, prediction=prediction, transformed_names=names,
                               transformed_values=[0.0]*22, class_values=terms, baseline=base)
    return {"status": report["status"], "prediction": prediction, "data_quality": report,
            "explanation": ex, "explanation_status": "verified", "research_only": True}


def summarize_without_inference(evidence):
    before = deepcopy(evidence)
    with patch.object(engine, "get_predictor", side_effect=AssertionError("Reasoning accessed predictor")):
        with patch.object(xai, "_get_tree_explainer", side_effect=AssertionError("Reasoning accessed SHAP")):
            with patch.object(quality, "get_training_reference", side_effect=AssertionError("Reasoning read reference")):
                summary = reasoning.build_reasoning_summary_v3_1(evidence)
    require(evidence == before, "Reasoning mutated its source evidence")
    json.dumps(summary, allow_nan=False)
    return summary


def check_complete(evidence):
    s = summarize_without_inference(evidence)
    p = evidence["prediction"]
    require(s["status"] == "complete" and s["explanation_status"] == "verified", "Incomplete reasoning")
    require(s["mortality_probability"] == p["mortality_probability"], "Probability changed")
    require(s["predicted_class"] == p["predicted_class"], "Class changed")
    require(s["threshold"] == engine.THRESHOLD, "Threshold changed")
    require(s["quality_warnings"] == evidence["data_quality"]["warnings"], "Warnings lost")
    attribution = s["attribution_summary"]
    require(len(attribution["grouped_contributions"]) == 11, "Omitted explanation features")
    require(math.isclose(attribution["reconstructed_probability"],p["mortality_probability"],
                         abs_tol=xai.ADD_TOL,rel_tol=0), "Reconstruction mismatch")
    require(all(r["shap_value"] > 0 for r in attribution["top_increasing_features"]), "Wrong positive direction")
    require(all(r["shap_value"] < 0 for r in attribution["top_decreasing_features"]), "Wrong negative direction")
    require(s["research_only"] is True and s["limitations"], "Research limitations missing")
    return s


def test_faults(valid):
    # Each modified envelope must be rejected despite any pre-existing "passed" flags.
    mutations = {
        "wrong_model": lambda e: e["prediction"].update(model_sha256="0"*64),
        "wrong_threshold": lambda e: e["prediction"].update(threshold=.185),
        "wrong_class": lambda e: e["prediction"].update(predicted_class=1-e["prediction"]["predicted_class"]),
        "nonfinite_probability": lambda e: e["prediction"].update(mortality_probability=float("nan")),
        "wrong_quality_reference": lambda e: e["data_quality"].update(reference_csv_sha256="0"*64),
        "wrong_quality_count": lambda e: e["data_quality"].update(missing_count=11),
        "changed_baseline": lambda e: e["explanation"].update(base_probability=.5),
        "changed_explanation_probability": lambda e: e["explanation"].update(mortality_probability=.5),
        "wrong_grouped_sum": lambda e: e["explanation"]["grouped_contributions"][0].update(shap_value=.9),
        "missing_detailed_term": lambda e: e["explanation"]["detailed_contributions"].pop(),
        "duplicate_grouped_feature": lambda e: e["explanation"]["grouped_contributions"].__setitem__(
            1, deepcopy(e["explanation"]["grouped_contributions"][0])),
        "false_verification": lambda e: e["explanation"].update(additivity_passed=False),
        "wrong_direction": lambda e: e["explanation"]["grouped_contributions"][0].update(direction="invalid"),
        "wrong_missing_flag": lambda e: e["explanation"]["grouped_contributions"][0].update(is_missing=True),
        "missing_research_marker": lambda e: e.update(research_only=False),
    }
    for name, change in mutations.items():
        bad = deepcopy(valid)
        change(bad)
        try:
            reasoning.build_reasoning_summary_v3_1(bad)
        except reasoning.ReasoningIntegrityError:
            pass
        else:
            raise AssertionError(f"Contradictory evidence accepted: {name}")
        result = reasoning.reasoning_agent_v3_1({"assessment_v3_1": bad})
        require(result.get("error") and "reasoning_summary" not in result, "Graph adapter did not fail closed")
        print(f"{name}: PASSED")
    print(f"Contradictory evidence rejected: {len(mutations)}/{len(mutations)}")


def test_rejected_and_failure(valid, rejected):
    s = summarize_without_inference(rejected)
    require(s["status"] == "rejected" and s["mortality_probability"] is None
            and not s["supporting_evidence"], "Rejected input produced a prediction")
    r = reasoning.reasoning_agent_v3_1({"assessment_v3_1": rejected})
    require(r.get("error") and r["reasoning_summary"]["status"] == "rejected", "Rejected input not routed as error")
    failure = deepcopy(valid)
    failure.update(explanation=None, explanation_status="failed", explanation_error="synthetic failure")
    s = summarize_without_inference(failure)
    require(s["status"] == "partial" and s["explanation_status"] == "failed"
            and s["attribution_summary"] is None and s["supporting_evidence"] == []
            and s["mortality_probability"] == valid["prediction"]["mortality_probability"],
            "SHAP failure lost prediction or invented evidence")
    require("unavailable" in s["interpretation"], "Failure not explicit")
    print("Rejected input and explicit SHAP failure: PASSED")


def fixture_tests():
    a = fixture(SYNTHETIC_A, .0413107121)
    b = fixture(SYNTHETIC_B, .7287023411)
    for e in (a,b):
        check_complete(e)
    print("Synthetic mathematical evidence and no redundant inference: PASSED")
    builder = reasoning.reasoning_agent_v3_1({"assessment_v3_1": a})
    require(builder["reasoning_summary"]["status"] == "complete", "Adapter failure")
    require(reasoning.reasoning_agent_v3_1({"error":"previous failure"}) == {"error":"previous failure"},
            "Upstream failure lost")
    print("Future graph node adapter: PASSED")
    t = engine.THRESHOLD
    for p, cls, near, relation in [
        (math.nextafter(t,0),0,True,"below_threshold"),
        (t,1,True,"equal_to_threshold"),
        (math.nextafter(t,1),1,True,"above_threshold"),
        (t-.01,0,True,"below_threshold"),
        (t+.01,1,True,"above_threshold"),
        (t-.010001,0,False,"below_threshold"),
        (t+.010001,1,False,"above_threshold"),
        (0.,0,False,"below_threshold"),(1.,1,False,"above_threshold"),
    ]:
        s = check_complete(fixture(SYNTHETIC_A,p))
        require(s["near_threshold"] is near and s["predicted_class"] == cls
                and s["threshold_relation"] == relation, "Threshold boundary mismatch")
    print("Exact classification and descriptive 1 pp sensitivity band: PASSED")
    for payload, code in [
        ({**SYNTHETIC_A,"lactate_mean":None},"partial_missingness"),
        ({**SYNTHETIC_A,**dict.fromkeys(quality.VITALS)},"all_vitals_missing"),
        ({**SYNTHETIC_A,**dict.fromkeys(quality.LABS)},"all_labs_missing"),
        ({**SYNTHETIC_A,"lactate_mean":10.},"above_training_p99:lactate_mean"),
    ]:
        s = check_complete(fixture(payload,.12))
        require(code in {w["code"] for w in s["quality_warnings"]}, "Quality warning lost")
    print("Partial and domain-wide missingness; empirical tail warnings: PASSED")
    # Top-feature labels from upstream are not trusted; rank verified rows instead.
    reordered = deepcopy(a)
    reordered["explanation"]["grouped_contributions"].reverse()
    reordered["explanation"]["detailed_contributions"].reverse()
    reordered["explanation"]["strongest_feature"] = {"feature":"made_up"}
    reordered["explanation"]["top_increasing_features"] = []
    require(check_complete(reordered) == check_complete(a), "Attribution ranking depends on untrusted summary/order")
    print("Order-independent attribution ranking: PASSED")
    test_rejected_and_failure(a, fixture({**SYNTHETIC_A,"spo2_mean":150},.1))
    test_faults(a)


def integration_tests():
    print("\nACTUAL LOCKED MODEL + SHAP INTEGRATION")
    print("="*60)
    partial = {**SYNTHETIC_A,"lactate_mean":None}
    for label, payload in [("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
                           ("Missing lactate",partial),
                           ("All vitals missing",{**SYNTHETIC_A,**dict.fromkeys(quality.VITALS)})]:
        evidence = xai.predict_and_explain_v3_1(payload)
        s = check_complete(evidence)
        print(f"\n{label}: PASSED | p={s['mortality_probability']:.10f} | class={s['predicted_class']}")
        print(s["interpretation"])
        print("Supporting evidence:")
        for line in s["supporting_evidence"]:
            print(" -", line)
    manual = check_complete(xai.predict_and_explain_v3_1(partial))
    database = check_complete(xai.predict_and_explain_v3_1({**partial,"lactate_mean":float("nan")},
                                                          input_mode="database"))
    require(math.isclose(manual["mortality_probability"],database["mortality_probability"],
                         rel_tol=0,abs_tol=xai.ADD_TOL), "Dual-mode probability mismatch")
    require(manual["predicted_class"] == database["predicted_class"]
            and manual["missing_features"] == database["missing_features"], "Dual-mode summary mismatch")
    m = {r["feature"]:r["shap_value"] for r in manual["attribution_summary"]["grouped_contributions"]}
    d = {r["feature"]:r["shap_value"] for r in database["attribution_summary"]["grouped_contributions"]}
    require(m.keys() == d.keys() and all(math.isclose(m[k],d[k],rel_tol=0,abs_tol=xai.ADD_TOL) for k in m),
            "Dual-mode SHAP summary mismatch")
    print("\nManual/database normalization parity: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-only", action="store_true")
    args = parser.parse_args()
    print("\nMIMIC-IV V3.1 REASONING AGENT TEST")
    print("="*60)
    fixture_tests()
    if args.fixtures_only:
        print("\nALL OFFLINE REASONING FIXTURE TESTS PASSED")
        print("Actual locked model/SHAP integration was NOT run.")
    else:
        integration_tests()
        print("\nALL V3.1 REASONING AGENT TESTS PASSED")
    print("Synthetic inputs only. No database, held-out test predictions, retraining, or threshold changes.")
    print("Research use only.")


if __name__ == "__main__":
    main()
