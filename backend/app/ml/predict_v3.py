
from pathlib import Path

import joblib
import pandas as pd

from app.ml.preprocessing_v3 import FEATURE_COLUMNS


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_DIR / "models" / "v3_random_forest.joblib"

THRESHOLD = 0.185


class MortalityPredictor:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, features: dict):

        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in features
        ]

        if missing_columns:
            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        data = pd.DataFrame(
            [{col: features[col] for col in FEATURE_COLUMNS}]
        )

        for col in FEATURE_COLUMNS:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        probability = float(
            self.model.predict_proba(data)[0, 1]
        )

        predicted_class = int(
            probability >= THRESHOLD
        )

        return {
            "mortality_probability": round(probability, 4),
            "mortality_percentage": round(
                probability * 100, 2
            ),
            "predicted_class": predicted_class,
            "threshold": THRESHOLD,
            "model_version": "v3_random_forest"
        }
