
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from app.ml.train_v2 import prepare_dataset


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"


def optimize_threshold():

    print("\nMIMIC-IV Threshold Optimization")

    # Load the validation-selected model
    model_path = MODEL_DIR / "mortality_best_v2.joblib"
    model = joblib.load(model_path)

    # Recreate the same patient-grouped split
    splits = prepare_dataset()

    X_val = splits["X_val"]
    y_val = splits["y_val"]

    # Predict validation probabilities
    probabilities = model.predict_proba(X_val)[:, 1]

    # Calculate precision-recall curve
    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            probabilities,
        )
    )

    # Precision/recall have one extra endpoint
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    best_index = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_index])

    print(f"\nBest F1 threshold: {best_threshold:.4f}")

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    print(
        "Precision:",
        round(precision_score(
            y_val, predictions, zero_division=0
        ), 4)
    )

    print(
        "Recall:",
        round(recall_score(
            y_val, predictions, zero_division=0
        ), 4)
    )

    print(
        "F1-score:",
        round(f1_score(
            y_val, predictions, zero_division=0
        ), 4)
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    # Save the selected threshold
    threshold_path = MODEL_DIR / "mortality_threshold_v2.joblib"

    joblib.dump(
        {"threshold": best_threshold},
        threshold_path,
    )

    print(f"\nThreshold saved: {threshold_path}")


if __name__ == "__main__":
    optimize_threshold()
