
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)

from app.ml.train_v2 import prepare_dataset


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"


def evaluate_final_model():

    print("\n====================================")
    print("MIMIC-IV FINAL MODEL EVALUATION")
    print("====================================")

    # 1. Load selected model
    model = joblib.load(
        MODEL_DIR / "mortality_best_v2.joblib"
    )

    # 2. Load validation-selected threshold
    threshold_data = joblib.load(
        MODEL_DIR / "mortality_threshold_v2.joblib"
    )

    threshold = float(threshold_data["threshold"])

    # 3. Load patient-grouped test data
    splits = prepare_dataset()

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    print(f"\nTest admissions: {len(X_test):,}")
    print(f"Selected threshold: {threshold:.6f}")

    # 4. Generate mortality probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # 5. Apply selected threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # 6. Calculate final metrics
    results = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, probabilities
        ),
        "brier_score": brier_score_loss(
            y_test, probabilities
        ),
    }

    print("\nFINAL TEST METRICS")
    print("------------------")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    # 7. Save metrics
    results_df = pd.DataFrame([results])

    results_path = MODEL_DIR / "final_evaluation_v2.csv"

    results_df.to_csv(results_path, index=False)

    print(f"\nResults saved: {results_path}")

    return results


if __name__ == "__main__":
    evaluate_final_model()
