from decimal import Decimal
from unittest.mock import patch
import json
import math
import numpy as np
import pandas as pd

from app.ml import data_quality_v3_1 as quality
from app.ml import predict_v3_1 as engine
from app.ml.test_predict_v3_1 import SYNTHETIC_A, require


def check_json(value):
    json.dumps(value,allow_nan=False)


def codes(report):
    return {item["code"] for item in report["warnings"]}


def main():
    print("\nMIMIC-IV V3.1 DATA QUALITY SAFEGUARDS TEST")
    print("="*60)
    ref=quality.get_training_reference()
    require(ref is quality.get_training_reference(),"Reference cache mismatch")
    require(set(ref.ranges)==set(engine.FEATURE_COLUMNS),"Reference schema mismatch")
    print("Verified training reference and cache: PASSED")

    # Empirical medians; pick an ordered heart-rate tuple if marginal medians differ.
    nominal={name:rr.median for name,rr in ref.ranges.items()}
    try:
        engine.validate_features(nominal)
    except engine.PredictionInputError:
        # The common feasible intersection is not guaranteed; use known valid synthetic input.
        nominal=dict(SYNTHETIC_A)
    with patch.object(engine,"predict_mortality_v3_1",side_effect=AssertionError("Quality-only call reached model")) as call:
        q=quality.assess_input_quality(nominal)
        require(q["status"] in ("accepted","accepted_with_warning"),"Valid inputs rejected")
        require(q["missing_count"]==0 and q["reference_verified"],"Nominal quality mismatch")
        check_json(q)
        # Single empirically outlying lactate, still within structural limits.
        tail=dict(nominal)
        high=ref.ranges["lactate_mean"].p99
        tail["lactate_mean"]=high+max(1,abs(high)*0.1)
        require(tail["lactate_mean"]<=engine.MAX_ABS_VALUE,"Fixture exceeds engineering limit")
        out=quality.assess_input_quality(tail)
        require("above_training_p99:lactate_mean" in codes(out),"Tail warning missing")
        require(out["status"]=="accepted_with_warning","Tail incorrectly rejected")
        print(f"Observed upper-tail warning (lactate): PASSED | p99={high:.4f}")
        low_ref=ref.ranges["spo2_mean"].p01
        if low_ref>0:
            low=dict(nominal); low["spo2_mean"]=low_ref/2
            require("below_training_p01:spo2_mean" in codes(quality.assess_input_quality(low)),
                    "Lower-tail warning missing")
            print("Observed lower-tail warning (SpO2): PASSED")
        else:
            print("Lower-tail SpO2 case not applicable to this reference.")
        edge=dict(nominal);edge["lactate_mean"]=high
        require("above_training_p99:lactate_mean" not in codes(quality.assess_input_quality(edge)),
                "Reference boundary should be inclusive")
        print("Empirical reference boundary: PASSED")
        partial={**nominal,"lactate_mean":None}
        report=quality.assess_input_quality(partial)
        require(report["missing_count"]==1 and report["missing_features"]==["lactate_mean"]
                and "partial_missingness" in codes(report),"Partial missingness mismatch")
        require(math.isclose(report["completeness_fraction"],10/11),"Completeness mismatch")
        print("Partial missingness and completeness: PASSED")
        vitals={**nominal,**{k:None for k in quality.VITALS}}
        labs={**nominal,**{k:None for k in quality.LABS}}
        require("all_vitals_missing" in codes(quality.assess_input_quality(vitals)),"Missing vital domain warning")
        require("all_labs_missing" in codes(quality.assess_input_quality(labs)),"Missing lab domain warning")
        print("Missing measurement-domain warnings: PASSED")

        db=dict(nominal)
        db.update(lactate_mean=np.nan, creatinine_mean=pd.NA, hemoglobin_mean=Decimal(str(nominal["hemoglobin_mean"])))
        report=quality.assess_input_quality(db,input_mode="database")
        require(report["missing_count"]==2 and set(report["missing_features"])=={"lactate_mean","creatinine_mean"},"DB null adapter mismatch")
        require(quality.assess_input_quality(db,input_mode="manual")["status"]=="rejected","Manual NaN/NA accepted")
        print("Database-row normalization and strict manual input: PASSED")
        check_json(report)

        invalid=[
            ("all_missing",{k:None for k in engine.FEATURE_COLUMNS},"manual"),
            ("manual_nan",{**nominal,"lactate_mean":np.nan},"manual"),
            ("boolean",{**nominal,"spo2_mean":True},"manual"),
            ("spo2_over_100",{**nominal,"spo2_mean":101},"manual"),
            ("numeric_string",{**nominal,"lactate_mean":"1.2"},"manual"),
            ("database_infinity",{**nominal,"lactate_mean":np.inf},"database"),
            ("extra_identifier",{**nominal,"stay_id":100},"database"),
            ("missing_required_key",{k:v for k,v in nominal.items() if k!="lactate_mean"},"manual"),
            ("database_nonfinite_decimal",{**nominal,"lactate_mean":Decimal("NaN")},"database"),
        ]
        for name,payload,mode in invalid:
            result=quality.predict_with_quality_v3_1(payload,input_mode=mode)
            require(result["status"]=="rejected" and result["prediction"] is None,
                    f"Invalid case accepted: {name}")
            check_json(result)
            print(f"{name}: PASSED")
        require(call.call_count==0,"Invalid or quality-only input reached model")
    # Reference integrity failures must not cause any prediction to be issued.
    with patch.object(quality,"get_training_reference",side_effect=quality.ReferenceIntegrityError("synthetic reference failure")):
        with patch.object(engine,"predict_mortality_v3_1",side_effect=AssertionError("Unverified reference reached model")) as call:
            try: quality.predict_with_quality_v3_1(nominal)
            except quality.ReferenceIntegrityError: pass
            else: raise AssertionError("Reference integrity failure did not stop inference")
            require(call.call_count==0,"Unverified reference reached predictor")
    print("Reference failure blocks inference: PASSED")

    print("\nGUARDED PREDICTION PARITY — SYNTHETIC INPUTS")
    for label,payload in (("nominal",nominal),("partial",partial),("empirical_tail",tail)):
        actual=quality.predict_with_quality_v3_1(payload)
        direct=engine.predict_mortality_v3_1(payload)
        p=actual["prediction"]
        require(p is not None,"Expected guarded prediction")
        require(math.isclose(p["mortality_probability"],direct["mortality_probability"],abs_tol=1e-10,rel_tol=0),"Guard changed probability")
        require(p["threshold"]==engine.THRESHOLD,"Threshold changed")
        require(p["predicted_class"]==int(p["mortality_probability"]>=engine.THRESHOLD),"Classification mismatch")
        require(actual["data_quality"]["reference_metadata_sha256"]==quality.REFERENCE_METADATA_SHA256,"Reference provenance mismatch")
        check_json(actual)
        print(f"{label}: status={actual['status']} probability={p['mortality_probability']:.8f} warnings={len(actual['data_quality']['warnings'])}: PASSED")

    manual=quality.predict_with_quality_v3_1(partial)
    db=quality.predict_with_quality_v3_1({**partial,"lactate_mean":np.nan},input_mode="database")
    require(math.isclose(manual["prediction"]["mortality_probability"],db["prediction"]["mortality_probability"],abs_tol=1e-10,rel_tol=0),"Dual-input prediction mismatch")
    require(manual["data_quality"]["missing_features"]==db["data_quality"]["missing_features"],"Dual-input missingness mismatch")
    print("Manual/database normalization parity: PASSED")
    print("\n"+"="*60)
    print("ALL V3.1 DATA QUALITY SAFEGUARD TESTS PASSED")
    print(f"Invalid inputs blocked before prediction: {len(invalid)}/{len(invalid)}")
    print("Model and threshold unchanged. No database calls, test-set predictions or agent changes.")
    print("Research use only.")


if __name__=="__main__":
    main()
