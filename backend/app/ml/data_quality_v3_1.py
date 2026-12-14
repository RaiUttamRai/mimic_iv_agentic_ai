from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from io import StringIO
from types import MappingProxyType
import csv
import json
import math
import re

import numpy as np
import pandas as pd

from app.ml import predict_v3_1 as engine

REFERENCE_RUN_ID = "20261212_230134_3dd68155"
REFERENCE_METADATA_SHA256 = "1725b20b8ad20485e34daeaaaff033efb34e264207835493272782236ff439c8"
REFERENCE_DIR = engine.EXPERIMENT_DIR / "robustness" / "extreme_invalid_inputs" / REFERENCE_RUN_ID
VITALS = engine.FEATURE_COLUMNS[:6]
LABS = engine.FEATURE_COLUMNS[6:]
REFERENCE_LIMITATION = (
    "P01/P99 are empirical training-cohort quantiles, not physiological normal ranges. "
    "Warnings identify data availability or unusual model inputs, not diagnoses, clinical "
    "risk categories, validated abstention rules, or individual predictive uncertainty."
)


class ReferenceIntegrityError(engine.ModelIntegrityError):
    """The training reference cannot be verified; do not issue a guarded prediction."""


@dataclass(frozen=True)
class ReferenceRange:
    p01: float
    median: float
    p99: float
    reference_count: int


@dataclass(frozen=True)
class ReferenceArtifact:
    ranges: Mapping
    csv_sha256: str
    metadata_sha256: str
    run_id: str


def _require(condition, message):
    if not condition:
        raise ReferenceIntegrityError(message)


def _load_reference():
    """Read exact bytes of pinned Phase 9.5.3 metadata and its declared CSV."""
    try:
        raw = engine._verified_bytes(REFERENCE_DIR / "extreme_invalid_input_metadata.json",
                                     REFERENCE_METADATA_SHA256)
        engine._verify_sidecar(REFERENCE_DIR / "extreme_invalid_input_metadata.sha256",
                               REFERENCE_METADATA_SHA256)
        md = json.loads(raw.decode("utf-8-sig"))
        expected = {
            "evaluation_status": "completed",
            "phase": "9.5.3",
            "experiment_id": engine.EXPERIMENT_ID,
            "run_id": REFERENCE_RUN_ID,
            "model_version": "v3_1_random_forest",
            "model_sha256": engine.MODEL_SHA256,
            "configuration_sha256": engine.CONFIG_SHA256,
            "artifact_manifest_sha256": engine.ARTIFACT_MANIFEST_SHA256,
            "threshold": engine.THRESHOLD,
            "threshold_rule": engine.THRESHOLD_RULE,
            "probability_method": "uncalibrated",
            "training_reference_stays": 47769,
            "reference_quantiles": [0.01, 0.99],
            "reference_source": "training only; structurally valid observed values",
            "technical_value_limit": engine.MAX_ABS_VALUE,
            "all_feature_keys_required": True,
            "missing_value_representation": "JSON null",
        }
        for key, value in expected.items():
            _require(md.get(key) == value, f"Reference metadata mismatch: {key}")
        for key in ("model_retrained", "preprocessor_refitted", "threshold_changed",
                    "probability_recalibrated", "test_set_predictions_performed",
                    "existing_agentic_system_modified", "patient_level_outputs_saved"):
            _require(md["execution_constraints"].get(key) is False, f"Reference constraint mismatch: {key}")
        digest = md["artifact_sha256"]["training_reference_ranges.csv"]
        _require(isinstance(digest,str) and re.fullmatch(r"[0-9a-f]{64}",digest),
                 "Invalid reference CSV hash.")
        csv_bytes = engine._verified_bytes(REFERENCE_DIR/"training_reference_ranges.csv",digest)
        reader = csv.DictReader(StringIO(csv_bytes.decode("utf-8-sig"),newline=""))
        fields = {"feature","p01","median","p99","reference_count"}
        _require(reader.fieldnames is not None and fields.issubset(reader.fieldnames),
                 "Reference CSV schema mismatch.")
        ranges = {}
        for row in reader:
            name = row["feature"]
            _require(name in engine.FEATURE_COLUMNS and name not in ranges,
                     "Unexpected or duplicate reference feature.")
            a,b,c = (float(row[k]) for k in ("p01","median","p99"))
            n = int(row["reference_count"])
            ceiling = 100.0 if name=="spo2_mean" else engine.MAX_ABS_VALUE
            _require(all(math.isfinite(v) for v in (a,b,c)) and 0<=a<=b<=c<=ceiling,
                     f"Invalid reference quantile ordering/domain: {name}")
            _require(0<n<=47769,f"Invalid reference sample count: {name}")
            ranges[name]=ReferenceRange(a,b,c,n)
        _require(set(ranges)==set(engine.FEATURE_COLUMNS),"Incomplete training reference schema.")
        return ReferenceArtifact(MappingProxyType(ranges),digest,REFERENCE_METADATA_SHA256,REFERENCE_RUN_ID)
    except ReferenceIntegrityError:
        raise
    except (engine.ModelIntegrityError,OSError,UnicodeError,KeyError,ValueError,TypeError,csv.Error) as exc:
        raise ReferenceIntegrityError("Failed to verify/load the pinned training reference.") from exc


@lru_cache(maxsize=1)
def get_training_reference():
    """In-memory verified immutable reference; restart process to recheck disk."""
    return _load_reference()


def normalize_database_features(features):
    """Explicit adapter for a trusted DB/pandas feature row, projected to 11 keys.

    SQL NULL, pandas.NA and floating NaN from a DB/pandas feature row become None.
    Finite Decimal values are converted to floats. Never coerce text or booleans,
    never guess units or treat infinity as missing. Do not use for manual input.
    """
    if not isinstance(features,Mapping):
        raise engine.PredictionInputError("Database features must be a projected mapping.")
    # Preserve keys so the existing strict guard rejects incomplete/extra columns.
    converted={}
    for name,value in features.items():
        if value is None or value is pd.NA:
            converted[name]=None
        elif isinstance(value,(float,np.floating)) and math.isnan(value):
            converted[name]=None
        elif isinstance(value,Decimal):
            if not value.is_finite():
                raise engine.PredictionInputError(f"{name}: non-finite Decimal.")
            try:
                converted[name]=float(value)
            except (OverflowError,ValueError) as exc:
                raise engine.PredictionInputError(f"{name}: Decimal conversion failed.") from exc
        else:
            converted[name]=value
    return converted


def _assess(features, input_mode):
    """Return (normalized payload or None, JSON-compatible quality report)."""
    if input_mode not in ("manual","database"):
        raise ValueError("input_mode must be 'manual' or 'database'.")
    try:
        payload = normalize_database_features(features) if input_mode=="database" else features
        normalized, missing = engine.validate_features(payload)
    except engine.PredictionInputError as exc:
        return None, {
            "status":"rejected", "input_mode":input_mode, "errors":[str(exc)], "warnings":[],
            "research_only":True, "reference_verified":False,
            "limitation":REFERENCE_LIMITATION,
        }

    ref=get_training_reference()
    notes=[]
    def warn(code, message, **details):
        notes.append({"code":code,"message":message,**details})
    if missing:
        warn("partial_missingness","One or more measurements are unavailable; the fitted pipeline handles missing inputs.",
             features=list(missing))
    if all(name in missing for name in VITALS):
        warn("all_vitals_missing","All vital-sign input features are missing. The earlier removal experiment showed substantial loss of discrimination.")
    if all(name in missing for name in LABS):
        warn("all_labs_missing","All laboratory input features are missing. The earlier removal experiment showed reduced discrimination.")
    outliers=[]
    for name,value in normalized.items():
        if value is None:
            continue
        rr=ref.ranges[name]
        if value < rr.p01 or value > rr.p99:
            direction="below_training_p01" if value<rr.p01 else "above_training_p99"
            detail={"feature":name,"direction":direction,"value":value,"p01":rr.p01,"p99":rr.p99}
            outliers.append(detail)
            warn(f"{direction}:{name}","Observed input lies outside the empirical training reference range.",**detail)
    return normalized,{
        "status":"accepted_with_warning" if notes else "accepted",
        "input_mode":input_mode,
        "errors":[],
        "warnings":notes,
        "feature_count":len(engine.FEATURE_COLUMNS),
        "observed_feature_count":len(engine.FEATURE_COLUMNS)-len(missing),
        "missing_count":len(missing),
        "missing_features":list(missing),
        "completeness_fraction":(len(engine.FEATURE_COLUMNS)-len(missing))/len(engine.FEATURE_COLUMNS),
        "observed_vital_feature_count":sum(normalized[k] is not None for k in VITALS),
        "observed_lab_feature_count":sum(normalized[k] is not None for k in LABS),
        "outside_training_range_count":len(outliers),
        "outside_training_range_features":outliers,
        "reference_verified":True,
        "reference_run_id":ref.run_id,
        "reference_csv_sha256":ref.csv_sha256,
        "reference_metadata_sha256":ref.metadata_sha256,
        "research_only":True,
        "limitation":REFERENCE_LIMITATION,
    }


def assess_input_quality(features, *, input_mode="manual"):
    """Quality assessment without loading or calling the model."""
    return _assess(features,input_mode)[1]


def predict_with_quality_v3_1(features, *, input_mode="manual"):
    """Canonical guarded prediction for both future agent branches.

    Rejected input returns prediction=None. Integrity/inference failures raise
    exceptions (not an invented risk estimate). Accepted stock predictor output
    retains its Phase 10.1 semantics; top-level status belongs to the full guard.
    """
    normalized,quality=_assess(features,input_mode)
    if normalized is None:
        return {"status":"rejected","prediction":None,"data_quality":quality,"research_only":True}
    prediction=engine.predict_mortality_v3_1(normalized)
    return {"status":quality["status"],"prediction":prediction,"data_quality":quality,"research_only":True}


def main():
    print("\nMIMIC-IV V3.1 DATA QUALITY SAFEGUARDS")
    print("="*60)
    reference=get_training_reference()
    print("Phase 9.5.3 reference metadata and CSV fingerprint: PASSED")
    print(f"Reference run: {reference.run_id}")
    print(f"Reference features: {len(reference.ranges)}")
    print(f"Reference CSV SHA256: {reference.csv_sha256}")
    print("\nEMPIRICAL TRAINING REFERENCE RANGES — NOT CLINICAL LIMITS")
    print(f"{'feature':24s} {'p01':>12s} {'median':>12s} {'p99':>12s} {'n':>8s}")
    for name in engine.FEATURE_COLUMNS:
        rr=reference.ranges[name]
        print(f"{name:24s} {rr.p01:12.5f} {rr.median:12.5f} {rr.p99:12.5f} {rr.reference_count:8d}")
    print("\nReference verified and cached. No model predictions performed.")
    print("Research use only.")


if __name__=="__main__":
    main()
