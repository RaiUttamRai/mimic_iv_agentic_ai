import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd

from app.ml import predict_v3_1 as engine


SYNTHETIC_A = {
    "heart_rate_mean": 80, "heart_rate_min": 65, "heart_rate_max": 95,
    "resp_rate_mean": 16, "spo2_mean": 98, "map_mean": 85,
    "lactate_mean": 1.2, "creatinine_mean": 0.9,
    "hemoglobin_mean": 13.5, "platelets_mean": 250, "wbc_mean": 7.5,
}
SYNTHETIC_B = {
    "heart_rate_mean": 125, "heart_rate_min": 100, "heart_rate_max": 150,
    "resp_rate_mean": 30, "spo2_mean": 89, "map_mean": 60,
    "lactate_mean": 5.5, "creatinine_mean": 3.2,
    "hemoglobin_mean": 8.5, "platelets_mean": 95, "wbc_mean": 20.5,
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def result_check(result):
    p = result["mortality_probability"]
    require(math.isfinite(p) and 0 <= p <= 1, "Invalid probability")
    require(result["threshold"] == engine.THRESHOLD, "Threshold changed")
    require(result["predicted_class"] == int(p >= engine.THRESHOLD), "Classification mismatch")
    require(result["mortality_percentage"] == round(p*100,2), "Display percentage mismatch")
    require(result["model_sha256"] == engine.MODEL_SHA256, "Wrong model")
    require(result["configuration_sha256"] == engine.CONFIG_SHA256, "Wrong configuration")
    require(result["research_only"] is True, "Research marker missing")
    require(result["observed_feature_count"] + result["missing_count"] == 11, "Input count mismatch")
    json.dumps(result, allow_nan=False)  # Must be API JSON-compatible.


def main():
    print("\nMIMIC-IV V3.1 LOCKED PREDICTOR TEST")
    print("=" * 60)
    predictor = engine.get_predictor()
    require(engine.get_predictor() is predictor, "Cache not reused")
    print("Locked model load and cache: PASSED")

    values = [SYNTHETIC_A, SYNTHETIC_B, {**SYNTHETIC_A, "lactate_mean": None}]
    print("\nSYNTHETIC PREDICTION AND PIPELINE PARITY")
    for label, features in zip(("A", "B", "partial missingness"), values):
        result = engine.predict_mortality_v3_1(features)
        result_check(result)
        # Direct inference from the same verified fitted pipeline. No training.
        frame = pd.DataFrame(
            [[np.nan if features[x] is None else float(features[x])
              for x in engine.FEATURE_COLUMNS]],
            columns=list(engine.FEATURE_COLUMNS),
        )
        expected = float(predictor._pipeline.predict_proba(frame)[0,1])
        require(math.isclose(expected,result["mortality_probability"],abs_tol=1e-10,rel_tol=0),
                "Prediction differs from direct pipeline")
        # Tiny summation differences are possible; exact boundary logic is tested below.
        if abs(expected-engine.THRESHOLD)>1e-10:
            require(result["predicted_class"] == int(expected>=engine.THRESHOLD),"Parity class mismatch")
        print(f"{label}: probability={result['mortality_probability']:.8f} "
              f"class={result['predicted_class']} status={result['status']}: PASSED")
    partial = engine.predict_mortality_v3_1(values[2])
    require(partial["missing_features"]==["lactate_mean"] and partial["missing_count"]==1
            and partial["status"]=="accepted_with_warning"
            and "partial_missingness" in partial["warnings"], "Missingness warning incorrect")

    print("\nREPEATABILITY AND FEATURE ORDER")
    first = engine.predict_mortality_v3_1(SYNTHETIC_A)
    for _ in range(5):
        result=engine.predict_mortality_v3_1(dict(reversed(list(SYNTHETIC_A.items()))))
        require(math.isclose(first["mortality_probability"],result["mortality_probability"],rel_tol=0,abs_tol=1e-10),"Repeatability mismatch")
        require(first["predicted_class"]==result["predicted_class"],"Repeatability class mismatch")
    print("Five repeat predictions with reordered keys: PASSED")

    print("\nEXACT THRESHOLD BOUNDARY")
    t = engine.THRESHOLD
    cases = [(math.nextafter(t,0.0),0),(t,1),(math.nextafter(t,1.0),1),(0.0,0),(1.0,1)]
    for value,expected in cases:
        require(engine.classify_probability(value)==expected,"Threshold comparator mismatch")
    print("Below, equal, above and endpoints: PASSED")

    invalid = {
        "not_mapping": [],
        "missing_key": {k:v for k,v in SYNTHETIC_A.items() if k!="lactate_mean"},
        "extra_key": {**SYNTHETIC_A,"age":65},
        "boolean": {**SYNTHETIC_A,"spo2_mean":True},
        "numeric_string": {**SYNTHETIC_A,"spo2_mean":"98"},
        "NaN": {**SYNTHETIC_A,"lactate_mean":float("nan")},
        "infinity": {**SYNTHETIC_A,"lactate_mean":float("inf")},
        "negative": {**SYNTHETIC_A,"lactate_mean":-1},
        "spo2_over_100": {**SYNTHETIC_A,"spo2_mean":101},
        "technical_bound": {**SYNTHETIC_A,"platelets_mean":1e13},
        "inconsistent_heart_rate": {**SYNTHETIC_A,"heart_rate_min":90},
        "all_missing": {k:None for k in engine.FEATURE_COLUMNS},
    }
    print("\nSTRUCTURAL REJECTION TESTS")
    with patch.object(engine,"get_predictor",side_effect=AssertionError("Invalid payload reached model")) as access:
        for label,payload in invalid.items():
            try:
                engine.predict_mortality_v3_1(payload)
            except engine.PredictionInputError:
                print(f"{label}: PASSED")
            else:
                raise AssertionError(f"Invalid payload accepted: {label}")
        require(access.call_count==0,"Invalid requests reached model loading/inference")

    print("\nARTIFACT VERIFICATION TEST")
    with TemporaryDirectory() as temp:
        path=Path(temp)/"synthetic_artifact.bin"
        original=b"test fixture only"
        expected=hashlib.sha256(original).hexdigest()
        path.write_bytes(original)
        require(engine._verified_bytes(path,expected)==original,"Intact artifact rejected")
        path.write_bytes(original+b"tampered")
        try:
            engine._verified_bytes(path,expected)
        except engine.ModelIntegrityError:
            pass
        else:
            raise AssertionError("Tampered artifact accepted")
    print("Intact fixture accepted; tampered fixture rejected: PASSED")
    # Confirm original locked files remain unchanged.
    for path,digest in (
        (engine.EXPERIMENT_DIR/"random_forest.joblib",engine.MODEL_SHA256),
        (engine.CONFIG_DIR/"final_model_config.json",engine.CONFIG_SHA256),
        (engine.CONFIG_DIR/"artifact_manifest.json",engine.ARTIFACT_MANIFEST_SHA256),
    ):
        engine._verified_bytes(path,digest)
    print("\n"+"="*60)
    print("ALL V3.1 LOCKED PREDICTOR TESTS PASSED")
    print(f"Structural rejection tests: {len(invalid)}/{len(invalid)}")
    print("Synthetic inputs only; no database, retraining, calibration, held-out test predictions or agent changes.")
    print("Research use only.")


if __name__ == "__main__":
    main()
