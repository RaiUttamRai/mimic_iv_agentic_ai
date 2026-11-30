
import math
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache

from app.ml.preprocessing_v3 import FEATURE_COLUMNS


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Model configuration
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "v3_random_forest.joblib"
)

MODEL_VERSION = "v3_random_forest"

THRESHOLD = 0.185


# Load trained model
@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# Validate clinical features
def validate_features(features: dict):

    if not isinstance(features, dict):
        raise ValueError("Features must be a dictionary")

    # Check missing features
    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Check unexpected features
    unexpected_features = [
        feature
        for feature in features
        if feature not in FEATURE_COLUMNS
    ]

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    validated_features = {}

    # Validate numerical values
    for feature in FEATURE_COLUMNS:

        value = features[feature]

        if isinstance(value, bool):
            raise ValueError(
                f"{feature} must be numerical"
            )

        try:
            value = float(value)

        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be numerical"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{feature} must be a finite number"
            )

        if value < 0:
            raise ValueError(
                f"{feature} cannot be negative"
            )

        validated_features[feature] = value

    # Validate heart rate consistency
    if not (
        validated_features["heart_rate_min"]
        <= validated_features["heart_rate_mean"]
        <= validated_features["heart_rate_max"]
    ):
        raise ValueError(
            "Heart rate must satisfy: "
            "minimum <= mean <= maximum"
        )

    # Validate oxygen saturation
    if not (
        0 <= validated_features["spo2_mean"] <= 100
    ):
        raise ValueError(
            "SpO2 must be between 0 and 100"
        )

    return validated_features


# Manual mortality prediction
def predict_manual_v3(features: dict):

    # Validate input features
    validated_features = validate_features(features)

    # Load trained model
    model = load_model()

    # Convert features into DataFrame
    X = pd.DataFrame([validated_features])

    # Maintain training feature order
    X = X[list(FEATURE_COLUMNS)]

    # Generate mortality probability
    probability = float(
        model.predict_proba(X)[0, 1]
    )

    # Apply classification threshold
    predicted_class = int(
        probability >= THRESHOLD
    )

    # Return prediction
    return {
        "model_version": MODEL_VERSION,
        "mortality_probability": round(probability, 4),
        "mortality_percentage": round(probability * 100, 2),
        "predicted_class": predicted_class,
        "threshold": THRESHOLD,
    }
