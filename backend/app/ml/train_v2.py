
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from app.ml.train import load_data
from app.ml.preprocessing import (
    FEATURE_COLUMNS,
    create_preprocessor,
)
from app.ml.validation import split_patient_data


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def prepare_dataset():
    df = load_data()

    df["age_at_admission"] = pd.to_numeric(
        df["age_at_admission"],
        errors="coerce",
    )

    df["mortality_target"] = pd.to_numeric(
        df["mortality_target"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["subject_id", "mortality_target"]
    )

    df = df[
        df["mortality_target"].isin([0, 1])
    ].copy()

    return split_patient_data(df, FEATURE_COLUMNS)


def evaluate_validation(model, X_val, y_val):
    probabilities = model.predict_proba(X_val)[:, 1]

    return {
        "roc_auc": roc_auc_score(
            y_val, probabilities
        ),
        "pr_auc": average_precision_score(
            y_val, probabilities
        ),
        "brier_score": brier_score_loss(
            y_val, probabilities
        ),
    }


def main():
    print("\nMIMIC-IV Version 2 Model Training")

    splits = prepare_dataset()

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]

    models = {
        "LR_Unweighted": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "LR_Balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "RF_Unweighted": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        ),
        "RF_Balanced": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    best_pr_auc = -1
    best_name = None
    best_pipeline = None

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        metrics = evaluate_validation(
            pipeline, X_val, y_val
        )

        results.append({
            "model": name,
            **metrics,
        })

        print(
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(
            f"PR-AUC: {metrics['pr_auc']:.4f}"
        )
        print(
            f"Brier score: {metrics['brier_score']:.4f}"
        )

        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_name = name
            best_pipeline = pipeline

    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values(
        "pr_auc", ascending=False
    )

    print("\nVERSION 2 VALIDATION COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        MODEL_DIR / "model_comparison_v2.csv",
        index=False,
    )

    # Save the best validation candidate
    model_path = MODEL_DIR / "mortality_best_v2.joblib"
    joblib.dump(best_pipeline, model_path)

    print(f"\nBest validation model: {best_name}")
    print(f"Best validation PR-AUC: {best_pr_auc:.4f}")
    print(f"Model saved: {model_path}")
    print("\nVersion 2 training completed!")

     


if __name__ == "__main__":
    main()
