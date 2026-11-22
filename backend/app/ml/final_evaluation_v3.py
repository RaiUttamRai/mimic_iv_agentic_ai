
from pathlib import Path

import joblib
import numpy as np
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

from app.ml.train_v3 import load_data, prepare_data


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "v3_random_forest.joblib"


def find_best_threshold(y_true, probabilities):
    """
    Select the threshold maximizing F1 on validation data.
    Never use test labels for threshold selection.
    """

    thresholds = np.arange(0.01, 0.501, 0.005)

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


def final_evaluation():
    print("\nMIMIC-IV VERSION 3 FINAL EVALUATION")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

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

    print("\nOptimizing threshold on validation set...")

    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    threshold, validation_f1 = find_best_threshold(
        y_val,
        val_probabilities,
    )

    print(f"Selected threshold: {threshold:.4f}")
    print(f"Validation F1: {validation_f1:.4f}")

    print("\nEvaluating untouched test set...")

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            y_test, test_predictions
        ),
        "precision": precision_score(
            y_test, test_predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test, test_predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test, test_predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test, test_probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, test_probabilities
        ),
        "brier_score": brier_score_loss(
            y_test, test_probabilities
        ),
    }

    print("\nFINAL TEST METRICS")
    print("-" * 40)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")
    print(
        confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1],
        )
    )

    results = pd.DataFrame(
        [metrics]
    )

    results["threshold"] = threshold
    results["validation_f1"] = validation_f1

    results.to_csv(
        MODEL_DIR / "v3_final_test_metrics.csv",
        index=False,
    )

    print("\nFinal evaluation completed!")
    print("Results saved successfully.")


if __name__ == "__main__":
    final_evaluation()
