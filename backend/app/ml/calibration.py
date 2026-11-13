
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from app.ml.train_v2 import prepare_dataset


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"


def analyze_calibration():

    print("\nMIMIC-IV Probability Calibration Analysis")

    # 1. Load selected Random Forest
    model = joblib.load(
        MODEL_DIR / "mortality_best_v2.joblib"
    )

    # 2. Load selected threshold
    threshold_data = joblib.load(
        MODEL_DIR / "mortality_threshold_v2.joblib"
    )

    threshold = threshold_data["threshold"]

    # 3. Recreate patient-grouped split
    splits = prepare_dataset()

    X_val = splits["X_val"]
    y_val = splits["y_val"]

    # 4. Generate mortality probabilities
    probabilities = model.predict_proba(X_val)[:, 1]

    print("\nProbability evaluation")
    print("----------------------")

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_val, probabilities), 4)
    )

    print(
        "PR-AUC:",
        round(
            average_precision_score(y_val, probabilities),
            4
        )
    )

    print(
        "Brier score:",
        round(
            brier_score_loss(y_val, probabilities),
            4
        )
    )

    print(
        "Mean predicted mortality:",
        round(np.mean(probabilities) * 100, 2),
        "%"
    )

    print(
        "Observed mortality:",
        round(np.mean(y_val) * 100, 2),
        "%"
    )

    # 5. Calibration curve data
    observed, predicted = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibration_df = pd.DataFrame({
        "mean_predicted_probability": predicted,
        "observed_mortality_rate": observed,
    })

    print("\nCalibration table")
    print(calibration_df.round(4).to_string(index=False))

    # 6. Evaluate selected threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("\nThreshold evaluation")
    print("--------------------")

    print(f"Threshold: {threshold:.4f}")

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
        "F1:",
        round(f1_score(
            y_val, predictions, zero_division=0
        ), 4)
    )

    print("\nConfusion matrix")
    print(confusion_matrix(y_val, predictions))

    # 7. Save calibration diagnostics
    output_path = MODEL_DIR / "calibration_analysis_v2.csv"

    calibration_df.to_csv(output_path, index=False)

    print(f"\nCalibration analysis saved: {output_path}")


if __name__ == "__main__":
    analyze_calibration()
