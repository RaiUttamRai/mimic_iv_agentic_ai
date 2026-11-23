
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from app.ml.train_v3 import load_data, prepare_data


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "v3_random_forest.joblib"


def analyze_calibration():
    print("\nMIMIC-IV VERSION 3 CALIBRATION ANALYSIS")

    model = joblib.load(MODEL_PATH)

    df = load_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_data(df)

    # Validation data is used for calibration analysis.
    probabilities = model.predict_proba(X_val)[:, 1]

    predicted, observed = None, None

    observed, predicted = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    print("\nCALIBRATION RESULTS")
    print(f"Brier score: {brier_score_loss(y_val, probabilities):.4f}")
    print(f"Observed mortality: {np.mean(y_val):.4f}")
    print(f"Mean predicted risk: {np.mean(probabilities):.4f}")

    print("\nPredicted risk | Observed mortality")

    for p, o in zip(predicted, observed):
        print(f"{p:.4f} | {o:.4f}")

    plt.figure(figsize=(7, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
        label="Random Forest",
    )

    plt.xlabel("Mean predicted mortality probability")
    plt.ylabel("Observed mortality rate")
    plt.title("MIMIC-IV V3 Calibration Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = MODEL_DIR / "v3_calibration_curve.png"

    plt.savefig(output_path, dpi=200)
    plt.show()

    print(f"\nCalibration plot saved: {output_path}")


if __name__ == "__main__":
    analyze_calibration()
