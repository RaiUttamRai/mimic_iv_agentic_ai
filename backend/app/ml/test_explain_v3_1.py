from unittest.mock import patch
import json
import math
import numpy as np

from app.ml import predict_v3_1 as engine, data_quality_v3_1 as quality, explain_v3_1 as xai
from app.ml.test_predict_v3_1 import SYNTHETIC_A,SYNTHETIC_B,require


def test_output(result, payload, mode="manual"):
    require(result["explanation_status"]=="verified",
            f"Expected verified explanation, got {result.get('explanation_error')}")
    p=result["prediction"];ex=result["explanation"]
    require(p is not None and ex is not None,"Missing output")
    require(ex["model_sha256"]==p["model_sha256"]==engine.MODEL_SHA256,"Model fingerprint mismatch")
    require(ex["threshold"]==p["threshold"]==engine.THRESHOLD,"Threshold changed")
    require(ex["positive_class"]==1 and ex["predicted_class"]==p["predicted_class"],"Class mismatch")
    require(ex["mortality_probability"]==p["mortality_probability"],"Prediction value mismatch")
    require(ex["original_feature_count"]==11 and ex["transformed_feature_count"]==22,"Feature count mismatch")
    require(ex["additivity_passed"] and ex["prediction_consistency_passed"],"Explanation checks failed")
    terms=ex["grouped_contributions"]
    details=ex["detailed_contributions"]
    require(len(terms)==11 and len(details)==22,"Attribution coverage mismatch")
    require({r["feature"] for r in terms}==set(engine.FEATURE_COLUMNS),"Wrong grouped features")
    require(abs(ex["base_probability"]+math.fsum(r["shap_value"] for r in terms)-p["mortality_probability"])<=xai.ADD_TOL,"Grouped reconstruction failed")
    require(abs(math.fsum(r["shap_value"] for r in details)-math.fsum(r["shap_value"] for r in terms))<=xai.ADD_TOL,"Detailed reconstruction failed")
    normalized,_=engine.validate_features(quality.normalize_database_features(payload) if mode=="database" else payload)
    for row in terms:
        require(row["is_missing"]==(normalized[row["feature"]] is None),"Missing flag mismatch")
        require(row["value"]==normalized[row["feature"]],"Raw value mismatch")
        require(math.isclose(row["numerical_contribution"]+row["missing_indicator_contribution"],row["shap_value"],abs_tol=1e-12,rel_tol=0),"Wrong grouped contribution")
    json.dumps(result,allow_nan=False)
    return ex


def print_summary(label,ex):
    print(f"\n{label}\n"+"-"*60)
    print(f"Mortality probability: {ex['mortality_probability']:.10f}")
    print(f"SHAP baseline: {ex['base_probability']:.10f}")
    print(f"Reconstructed probability: {ex['reconstructed_probability']:.10f}")
    print(f"Additivity error: {ex['additivity_error']:.3e}")
    print("FEATURE CONTRIBUTIONS (percentage points)")
    for r in ex["grouped_contributions"]:
        print(f"{r['feature']:24s} {r['contribution_pp']:+9.4f}  missing={r['is_missing']}")


def test_shape_and_grouping():
    values=np.linspace(-.01,.02,22)
    arr=np.stack([-values,values],axis=-1)[None,:,:]
    out,base=xai._positive_class_values(arr,np.array([.9,.1]),22)
    old,oldbase=xai._positive_class_values([-values[None,:],values[None,:]],[.9,.1],22)
    require(np.array_equal(out,old) and base==oldbase==.1,"SHAP class extraction mismatch")
    try:xai._positive_class_values(values[None,:],[.9,.1],22)
    except xai.ExplanationError:pass
    else:raise AssertionError("Ambiguous SHAP shape accepted")
    print("Modern and legacy SHAP positive-class shape checks: PASSED")


def main():
    print("\nMIMIC-IV V3.1 SHAP INTEGRATION TEST")
    print("="*60)
    test_shape_and_grouping()
    p=engine.get_predictor()
    names=p._pipeline.named_steps["preprocessor"].get_feature_names_out()
    require(len(xai._feature_mapping(names))==22,"Feature mapping failed")
    print("Locked transformed feature mapping: PASSED")
    a=xai.predict_and_explain_v3_1(SYNTHETIC_A)
    b=xai.predict_and_explain_v3_1(SYNTHETIC_B)
    partial={**SYNTHETIC_A,"lactate_mean":None}
    c=xai.predict_and_explain_v3_1(partial)
    ex_a=test_output(a,SYNTHETIC_A)
    ex_b=test_output(b,SYNTHETIC_B)
    ex_c=test_output(c,partial)
    for label,ex in (("Synthetic A",ex_a),("Synthetic B",ex_b),("Missing lactate",ex_c)):
        print_summary(label,ex)
    lactate=next(row for row in ex_c["grouped_contributions"] if row["feature"]=="lactate_mean")
    require(lactate["is_missing"] and lactate["value"] is None,"Missing measurement incorrectly reported")
    require("partial_missingness" in {w["code"] for w in c["data_quality"]["warnings"]},"Quality warning lost")
    print("Missingness contribution and warning preservation: PASSED")

    db=xai.predict_and_explain_v3_1({**partial,"lactate_mean":np.nan},input_mode="database")
    ex_db=test_output(db,{**partial,"lactate_mean":np.nan},"database")
    require(math.isclose(ex_db["mortality_probability"],ex_c["mortality_probability"],abs_tol=1e-10,rel_tol=0),"Dual-mode probability mismatch")
    vals=lambda x:{r["feature"]:r["shap_value"] for r in x["grouped_contributions"]}
    d,e=vals(ex_db),vals(ex_c)
    require(d.keys()==e.keys() and all(math.isclose(d[k],e[k],abs_tol=xai.ADD_TOL,rel_tol=0) for k in d),"Dual-mode SHAP mismatch")
    repeated=xai.predict_and_explain_v3_1(dict(reversed(list(SYNTHETIC_A.items()))))
    ex_repeat=test_output(repeated,SYNTHETIC_A)
    require(all(math.isclose(vals(ex_repeat)[k],vals(ex_a)[k],abs_tol=xai.ADD_TOL,rel_tol=0) for k in vals(ex_a)),"Reordered inputs changed SHAP")
    print("Database/manual parity and reordered feature consistency: PASSED")

    with patch.object(engine,"get_predictor",side_effect=AssertionError("Rejected input reached model")) as model_access:
        with patch.object(xai,"_get_tree_explainer",side_effect=AssertionError("Rejected input reached SHAP")) as shap_access:
            for payload in ({k:None for k in engine.FEATURE_COLUMNS},{**SYNTHETIC_A,"spo2_mean":150}):
                bad=xai.predict_and_explain_v3_1(payload)
                require(bad["status"]=="rejected" and bad["prediction"] is None
                        and bad["explanation"] is None and bad["explanation_status"]=="not_performed","Invalid result")
            require(model_access.call_count==0 and shap_access.call_count==0,"Invalid input reached prediction/explanation")
    print("Rejected inputs bypass prediction and SHAP: PASSED")
    with patch.object(xai,"_positive_class_values",side_effect=xai.ExplanationError("synthetic explanation failure")):
        failure=xai.predict_and_explain_v3_1(SYNTHETIC_A)
        require(failure["explanation_status"]=="failed" and failure["explanation"] is None
                and failure["prediction"] is not None,"Explanation failure not reported correctly")
    print("Explanation failure is explicit; no fabricated contributions: PASSED")

    # Deliberately perturb a verified baseline; reconstruction must reject it.
    normalized,_=engine.validate_features(SYNTHETIC_A)
    detail=ex_a["detailed_contributions"]
    try:
        xai._build_explanation(normalized=normalized,prediction=a["prediction"],
            transformed_names=[r["transformed_feature"] for r in detail],
            transformed_values=[r["transformed_value"] for r in detail],
            class_values=[r["shap_value"] for r in detail],
            baseline=ex_a["base_probability"]+.01)
    except xai.ExplanationError: pass
    else: raise AssertionError("Inconsistent SHAP reconstruction accepted")
    print("Deliberately inconsistent SHAP reconstruction rejected: PASSED")
    print("\n"+"="*60)
    print("ALL V3.1 SHAP INTEGRATION TESTS PASSED")
    print("No database calls, new held-out predictions, retraining, calibration or threshold changes.")
    print("Research use only.")


if __name__=="__main__":
    main()
