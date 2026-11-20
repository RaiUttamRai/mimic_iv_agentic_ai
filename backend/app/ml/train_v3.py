from pathlib import Path

import joblib
import pandas as pd

from sqlalchemy import text
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from app.database import engine
from app.ml.preprocessing_v3 import (
    FEATURE_COLUMNS,
    create_preprocessor,
)


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    query = text("""
        SELECT *
        FROM ml.mortality_features_v3_clean
    """)

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    print(f"Loaded {len(df):,} ICU stays")
    return df


def prepare_data(df):
    df = df.dropna(
        subset=["subject_id", "mortality_target"]
    ).copy()

    df = df[
        df["mortality_target"].isin([0, 1])
    ].copy()

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    X = df[FEATURE_COLUMNS]
    y = df["mortality_target"].astype(int)
    groups = df["subject_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42,
    )

    train_val_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train_val = X.iloc[train_val_idx]
    y_train_val = y.iloc[train_val_idx]
    groups_train_val = groups.iloc[train_val_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    validation_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=43,
    )

    train_idx, val_idx = next(
        validation_splitter.split(
            X_train_val,
            y_train_val,
            groups=groups_train_val,
        )
    )

    X_train = X_train_val.iloc[train_idx]
    X_val = X_train_val.iloc[val_idx]

    y_train = y_train_val.iloc[train_idx]
    y_val = y_train_val.iloc[val_idx]

    print(f"Training: {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Testing: {len(X_test):,}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate_validation(model, X_val, y_val):
    probabilities = model.predict_proba(X_val)[:, 1]

    return {
        "roc_auc": roc_auc_score(y_val, probabilities),
        "pr_auc": average_precision_score(
            y_val, probabilities
        ),
        "brier_score": brier_score_loss(
            y_val, probabilities
        ),
    }


def train_models():
    print("\nMIMIC-IV VERSION 3 TRAINING")

    df = load_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_data(df)

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}

    for name, classifier in classifiers.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        metrics = evaluate_validation(
            pipeline,
            X_val,
            y_val,
        )

        results[name] = metrics

        filename = name.lower().replace(" ", "_")
        model_path = MODEL_DIR / f"v3_{filename}.joblib"

        joblib.dump(pipeline, model_path)

        print(f"Model saved: {model_path}")
        print(metrics)

    comparison = pd.DataFrame(results).T

    print("\nVERSION 3 VALIDATION COMPARISON")
    print(comparison.round(4).to_string())

    comparison.to_csv(
        MODEL_DIR / "v3_validation_comparison.csv"
    )

    best_model = comparison["pr_auc"].idxmax()

    print(f"\nBest validation model: {best_model}")
    print("Test set reserved for final evaluation.")


if __name__ == "__main__":
    train_models()