from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from threading import Lock
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parents[3]
EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"
EXPERIMENT_DIR = PROJECT_DIR / "models" / "experiments" / "v3_1" / EXPERIMENT_ID
CONFIG_DIR = EXPERIMENT_DIR / "final_model_configuration"
CONFIG_SHA256 = "a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2"
ARTIFACT_MANIFEST_SHA256 = "2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c"
MODEL_SHA256 = "6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb"
THRESHOLD = 0.10802850450870666
FEATURE_COLUMNS = (
    "heart_rate_mean", "heart_rate_min", "heart_rate_max",
    "resp_rate_mean", "spo2_mean", "map_mean", "lactate_mean",
    "creatinine_mean", "hemoglobin_mean", "platelets_mean", "wbc_mean",
)
MAX_ABS_VALUE = 1e12  # Engineering guard from Phase 9.5.3, not a clinical limit.
OBSERVATION_WINDOW_HOURS = 24
THRESHOLD_RULE = "probability >= threshold"
DISCLAIMER = (
    "Retrospective research model only; not validated for clinical decisions. "
    "Inputs must summarize the same first-24-hour observation window and use "
    "the training feature definitions and units. The predicted class is a "
    "thresholded model output, not a diagnosis or a guaranteed outcome."
)


class ModelIntegrityError(RuntimeError):
    """Locked model or configuration could not be verified."""


class PredictionInputError(ValueError):
    """Structurally invalid research input."""


class PredictionExecutionError(RuntimeError):
    """Verified model did not return a valid probability."""


def _check(condition, message):
    if not condition:
        raise ModelIntegrityError(message)


def _verified_bytes(path, expected_sha256):
    """Use the exact verified bytes; never deserialize an unchecked file."""
    path = Path(path)
    try:
        if path.is_symlink() or not path.is_file():
            raise ModelIntegrityError(f"Missing or linked artifact: {path}")
        data = path.read_bytes()
    except OSError as exc:
        raise ModelIntegrityError(f"Unable to read artifact: {path}") from exc
    actual = hashlib.sha256(data).hexdigest()
    _check(actual == expected_sha256, f"SHA256 mismatch: {path}")
    return data


def _verify_sidecar(path, expected):
    try:
        _check(path.is_file() and not path.is_symlink(), f"Missing fingerprint: {path}")
        tokens = path.read_text(encoding="utf-8-sig").split()
    except OSError as exc:
        raise ModelIntegrityError(f"Unable to read fingerprint: {path}") from exc
    _check(bool(tokens) and tokens[0].lower() == expected, f"Fingerprint mismatch: {path}")


def validate_features(features):
    """Basic structural validation only. All keys required; None means missing.

    Does not infer units, replace extreme values or assess clinical plausibility.
    The full empirical data-quality policy is a separate Phase 10.2 task.
    """
    if not isinstance(features, Mapping):
        raise PredictionInputError("Features must be a mapping of the 11 required names.")
    missing_keys = [name for name in FEATURE_COLUMNS if name not in features]
    if missing_keys:
        raise PredictionInputError(f"Missing required features: {missing_keys}")
    if any(name not in FEATURE_COLUMNS for name in features):
        raise PredictionInputError("Unexpected feature keys; provide only the 11 model inputs.")

    normalized = {}
    for name in FEATURE_COLUMNS:
        value = features[name]
        if value is None:
            normalized[name] = None
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise PredictionInputError(f"{name}: expected a numeric value or None.")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise PredictionInputError(f"{name}: numeric conversion failed.") from exc
        if not math.isfinite(value):
            raise PredictionInputError(f"{name}: non-finite value; use None for missing measurements.")
        if value < 0 or value > MAX_ABS_VALUE:
            raise PredictionInputError(f"{name}: outside structural numeric bounds.")
        if name == "spo2_mean" and value > 100:
            raise PredictionInputError("spo2_mean: expected a percentage between 0 and 100.")
        normalized[name] = value

    for lower, upper in (
        ("heart_rate_min", "heart_rate_mean"),
        ("heart_rate_mean", "heart_rate_max"),
        ("heart_rate_min", "heart_rate_max"),
    ):
        a, b = normalized[lower], normalized[upper]
        if a is not None and b is not None and a > b:
            raise PredictionInputError(f"Inconsistent heart-rate summaries: {lower} > {upper}.")

    missing = [name for name in FEATURE_COLUMNS if normalized[name] is None]
    if len(missing) == len(FEATURE_COLUMNS):
        raise PredictionInputError("All features are missing; prediction withheld.")
    return normalized, missing


def classify_probability(probability):
    """The exact locked research classification rule, with no early rounding."""
    if isinstance(probability, (bool, np.bool_)) or not isinstance(probability, Real):
        raise PredictionExecutionError("Model probability is not numeric.")
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise PredictionExecutionError("Model probability must be finite and in [0, 1].")
    return int(value >= THRESHOLD)


@dataclass(frozen=True)
class ModelProvenance:
    model_version: str
    experiment_id: str = EXPERIMENT_ID
    model_sha256: str = MODEL_SHA256
    configuration_sha256: str = CONFIG_SHA256
    artifact_manifest_sha256: str = ARTIFACT_MANIFEST_SHA256


class LockedMortalityPredictor:
    """Read-only inference interface for the known, pinned research artifact."""

    def __init__(self):
        config, pipeline, transformed_names = self._load()
        self._pipeline = pipeline
        self._transformed_names = tuple(transformed_names)
        self._provenance = ModelProvenance(
            model_version=config["model_version"], experiment_id=EXPERIMENT_ID,
            model_sha256=MODEL_SHA256, configuration_sha256=CONFIG_SHA256,
            artifact_manifest_sha256=ARTIFACT_MANIFEST_SHA256,
        )
        # Serializes access to shared fitted pipeline without changing its parameters.
        self._predict_lock = Lock()

    @staticmethod
    def _load():
        config_json = _verified_bytes(CONFIG_DIR / "final_model_config.json", CONFIG_SHA256)
        _verify_sidecar(CONFIG_DIR / "final_model_config.sha256", CONFIG_SHA256)
        _verified_bytes(CONFIG_DIR / "artifact_manifest.json", ARTIFACT_MANIFEST_SHA256)
        _verify_sidecar(CONFIG_DIR / "artifact_manifest.sha256", ARTIFACT_MANIFEST_SHA256)

        try:
            config = json.loads(config_json.decode("utf-8-sig"))
            _check(config["configuration_status"] == "locked", "Configuration not locked.")
            _check(config["experiment_id"] == EXPERIMENT_ID, "Wrong experiment ID.")
            _check(isinstance(config["model_version"], str) and bool(config["model_version"]),
                   "Missing model version.")
            _check(config["prediction"]["threshold_locked"] is True, "Threshold not locked.")
            _check(config["prediction"]["threshold"] == THRESHOLD, "Locked threshold mismatch.")
            _check(config["features"]["columns"] == list(FEATURE_COLUMNS), "Feature schema mismatch.")
            _check(config["model"]["sha256"] == MODEL_SHA256, "Model hash does not match configuration.")
            _check(config["model"]["positive_class"] == 1, "Wrong positive class.")
            _check(config["model"]["probability_method"] == "uncalibrated", "Wrong probability method.")
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelIntegrityError("Invalid locked configuration schema.") from exc

        # joblib uses pickle: load ONLY this trusted, pinned local artifact.
        # Hash the exact byte stream subsequently supplied to joblib.load.
        model_bytes = _verified_bytes(EXPERIMENT_DIR / "random_forest.joblib", MODEL_SHA256)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                pipeline = joblib.load(BytesIO(model_bytes))
        except Exception as exc:
            raise ModelIntegrityError(
                "Verified artifact could not be loaded. Check the original training environment/package versions."
            ) from exc
        try:
            _check(isinstance(pipeline, Pipeline), "Expected fitted scikit-learn Pipeline.")
            _check(list(pipeline.feature_names_in_) == list(FEATURE_COLUMNS),
                   "Fitted raw feature schema mismatch.")
            _check(list(pipeline.classes_) == [0, 1], "Fitted classifier classes mismatch.")
            _check(isinstance(pipeline.named_steps["classifier"], RandomForestClassifier),
                   "Expected fitted Random Forest classifier.")
            # The original pipeline is retained; do not refit or reorder its features.
            transformed = pipeline.named_steps["preprocessor"].get_feature_names_out()
            _check(len(transformed) == 22 and len(set(transformed)) == 22,
                   "Unexpected transformed feature schema.")
            _check(pipeline.named_steps["classifier"].n_features_in_ == 22,
                   "Classifier feature count mismatch.")
        except (KeyError, AttributeError, TypeError) as exc:
            raise ModelIntegrityError("Fitted pipeline schema verification failed.") from exc
        return config, pipeline, transformed

    @property
    def provenance(self):
        return self._provenance

    @property
    def feature_columns(self):
        return FEATURE_COLUMNS

    @property
    def transformed_feature_count(self):
        return len(self._transformed_names)

    def predict(self, features):
        normalized, missing = validate_features(features)
        frame = pd.DataFrame(
            [[np.nan if normalized[name] is None else normalized[name]
              for name in FEATURE_COLUMNS]],
            columns=list(FEATURE_COLUMNS), dtype=float,
        )
        try:
            with self._predict_lock:
                probabilities = np.asarray(self._pipeline.predict_proba(frame), dtype=float)
        except Exception as exc:
            raise PredictionExecutionError("Locked model inference failed.") from exc
        if (probabilities.shape != (1, 2) or not np.isfinite(probabilities).all()
                or not ((probabilities >= 0) & (probabilities <= 1)).all()
                or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-10)):
            raise PredictionExecutionError("Invalid model probability output.")
        probability = float(probabilities[0, 1])
        predicted_class = classify_probability(probability)
        return {
            "status": "accepted_with_warning" if missing else "accepted",
            "model_version": self.provenance.model_version,
            "experiment_id": self.provenance.experiment_id,
            "model_sha256": self.provenance.model_sha256,
            "configuration_sha256": self.provenance.configuration_sha256,
            "artifact_manifest_sha256": self.provenance.artifact_manifest_sha256,
            "research_only": True,
            "prediction_target": "In-hospital mortality",
            "observation_window_hours": OBSERVATION_WINDOW_HOURS,
            "probability_method": "uncalibrated",
            "mortality_probability": probability,
            "mortality_percentage": round(probability * 100, 2),
            "threshold": THRESHOLD,
            "threshold_rule": THRESHOLD_RULE,
            "predicted_class": predicted_class,
            "risk_status": "at_or_above_threshold" if predicted_class else "below_threshold",
            "absolute_threshold_distance": abs(probability - THRESHOLD),
            "feature_count": len(FEATURE_COLUMNS),
            "observed_feature_count": len(FEATURE_COLUMNS) - len(missing),
            "missing_count": len(missing),
            "missing_features": missing,
            "warnings": ["partial_missingness"] if missing else [],
            "disclaimer": DISCLAIMER,
        }


# Lazy, per-process cache: invalid requests can be rejected even before model loading.
# Verified in-memory artifact is reused; restart process to revalidate files on disk.
_cached_predictor = None
_cache_lock = Lock()


def get_predictor():
    global _cached_predictor
    with _cache_lock:
        if _cached_predictor is None:
            _cached_predictor = LockedMortalityPredictor()
        return _cached_predictor


def predict_mortality_v3_1(features):
    """Canonical standalone API for future manual and database agent integration."""
    normalized, _ = validate_features(features)
    return get_predictor().predict(normalized)


def main():
    print("\nMIMIC-IV LOCKED V3.1 PREDICTION ENGINE")
    print("=" * 60)
    predictor = get_predictor()
    print("Locked configuration and manifest: PASSED")
    print("Model fingerprint, fitted pipeline and schema: PASSED")
    print(f"Experiment: {predictor.provenance.experiment_id}")
    print(f"Model version: {predictor.provenance.model_version}")
    print(f"Input features: {len(predictor.feature_columns)}")
    print(f"Transformed features: {predictor.transformed_feature_count}")
    print(f"Locked threshold: {THRESHOLD!r}")
    print("Model loaded and cached. No predictions performed.")
    print("Research use only. Run the separate synthetic smoke test next.")


if __name__ == "__main__":
    main()
