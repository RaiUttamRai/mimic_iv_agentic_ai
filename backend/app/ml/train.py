
from pathlib import Path

import pandas as pd
import joblib

from sqlalchemy import text

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.database import engine
from app.ml.preprocessing import (
    FEATURE_COLUMNS,
    create_preprocessor,
)
from app.ml.evaluate import evaluate_model


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA FROM POSTGRESQL
# ==========================================

def load_data():
    query = text("""
        SELECT
            subject_id,
            hadm_id,
            gender,
            age_at_admission,
            admission_type,
            admission_location,
            insurance,
            mortality_target
        FROM ml.mortality_features_v1
    """)

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    print(f"\nLoaded {len(df):,} records from PostgreSQL")

    return df


# ==========================================
# 3. PREPARE DATA
# ==========================================

def prepare_data(df):
    df = df.copy()

    # Convert numerical columns
    df["age_at_admission"] = pd.to_numeric(
        df["age_at_admission"],
        errors="coerce",
    )

    df["mortality_target"] = pd.to_numeric(
        df["mortality_target"],
        errors="coerce",
    )

    # Remove missing patient IDs and targets
    df = df.dropna(
        subset=["subject_id", "mortality_target"]
    )

    # Keep only binary mortality outcomes
    df = df[
        df["mortality_target"].isin([0, 1])
    ].copy()

    # Features and target
    X = df[FEATURE_COLUMNS]
    y = df["mortality_target"].astype(int)

    # Split by patient to prevent data leakage
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(
            X,
            y,
            groups=df["subject_id"],
        )
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("\n========== DATASET SPLIT ==========")
    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")

    print(
        f"Training mortality rate: "
        f"{y_train.mean() * 100:.2f}%"
    )

    print(
        f"Testing mortality rate: "
        f"{y_test.mean() * 100:.2f}%"
    )

    return X_train, X_test, y_train, y_test


# ==========================================
# 4. TRAIN LOGISTIC REGRESSION
# ==========================================

def train_logistic_regression(
    X_train,
    X_test,
    y_train,
    y_test,
):
    print("\n===================================")
    print("TRAINING LOGISTIC REGRESSION")
    print("===================================")

    pipeline = Pipeline([
        (
            "preprocessor",
            create_preprocessor(),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)

    print("\nLogistic Regression training completed!")

    results = evaluate_model(
        pipeline,
        X_test,
        y_test,
    )

    model_path = (
        MODEL_DIR / "mortality_logistic_regression.joblib"
    )

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved: {model_path}")

    return results


# ==========================================
# 5. TRAIN RANDOM FOREST
# ==========================================

def train_random_forest(
    X_train,
    X_test,
    y_train,
    y_test,
):
    print("\n===================================")
    print("TRAINING RANDOM FOREST")
    print("===================================")

    pipeline = Pipeline([
        (
            "preprocessor",
            create_preprocessor(),
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)

    print("\nRandom Forest training completed!")

    results = evaluate_model(
        pipeline,
        X_test,
        y_test,
    )

    model_path = (
        MODEL_DIR / "mortality_random_forest.joblib"
    )

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved: {model_path}")

    return results


# ==========================================
# 6. COMPARE MODELS
# ==========================================

def compare_models(lr_results, rf_results):
    comparison = pd.DataFrame({
        "Logistic Regression": lr_results,
        "Random Forest": rf_results,
    }).T

    print("\n===================================")
    print("MODEL COMPARISON")
    print("===================================")

    print(comparison.round(4).to_string())

    # Higher PR-AUC is useful for rare mortality events
    best_model = comparison["pr_auc"].idxmax()

    print(
        f"\nHigher PR-AUC in this experiment: "
        f"{best_model}"
    )

    comparison_path = (
        MODEL_DIR / "model_comparison.csv"
    )

    comparison.to_csv(comparison_path)

    print(f"\nComparison saved: {comparison_path}")

    return comparison


# ==========================================
# 7. MAIN TRAINING FUNCTION
# ==========================================

def train_models():
    print("\n===================================")
    print("MIMIC-IV MORTALITY PREDICTION")
    print("===================================")

    # Load data
    df = load_data()

    # Prepare data and split by patient
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Train Logistic Regression
    lr_results = train_logistic_regression(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    # Train Random Forest
    rf_results = train_random_forest(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    # Compare models
    comparison = compare_models(
        lr_results,
        rf_results,
    )

    print("\n===================================")
    print("ALL MODEL TRAINING COMPLETED")
    print("===================================")

    return comparison


# ==========================================
# 8. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    train_models()
