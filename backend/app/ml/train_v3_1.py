
import json
import hashlib
import platform
import time
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
import sqlalchemy

from sqlalchemy import text

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from app.database import engine

from app.ml.preprocessing_v3 import (
    FEATURE_COLUMNS,
    create_preprocessor
)

from app.ml.experiment_config import (
    PROJECT_DIR,
    EXPERIMENT_DIR,
    EXPERIMENT_VERSION,
    DATASET_NAME,
    TARGET_COLUMN,
    GROUP_COLUMN,
    OBSERVATION_WINDOW_HOURS,
    RANDOM_STATE,
    MODEL_SELECTION_METRIC,
    SPLIT_MANIFEST_PATH,
    SPLIT_METADATA_PATH,
    LOGISTIC_REGRESSION_PARAMS,
    RANDOM_FOREST_PARAMS
)


# ============================================================
# FILE HASH
# ============================================================

def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# DATASET FINGERPRINT
# ============================================================

def generate_dataset_fingerprint(df):

    columns = [
        "subject_id",
        "stay_id",
        TARGET_COLUMN,
        *FEATURE_COLUMNS
    ]

    fingerprint_df = df[columns].copy()

    for column in FEATURE_COLUMNS:

        fingerprint_df[column] = pd.to_numeric(
            fingerprint_df[column],
            errors="coerce"
        )

    fingerprint_df = fingerprint_df.sort_values(
        ["subject_id", "stay_id"]
    ).reset_index(drop=True)

    dataset_bytes = fingerprint_df.to_csv(
        index=False,
        na_rep="NaN",
        lineterminator="\n"
    ).encode("utf-8")

    return hashlib.sha256(
        dataset_bytes
    ).hexdigest()


# ============================================================
# LOAD DATASET
# ============================================================

def load_data():

    print("\nLOADING DATASET")
    print("=" * 60)

    query = text("""
        SELECT *
        FROM ml.mortality_features_v3_clean
        ORDER BY subject_id, stay_id
    """)

    with engine.connect() as connection:

        df = pd.read_sql(
            query,
            connection
        )

    print(f"ICU stays: {len(df):,}")

    print(
        f"Unique patients: "
        f"{df['subject_id'].nunique():,}"
    )

    return df


# ============================================================
# LOAD VALIDATION METADATA
# ============================================================

def load_split_metadata():

    if not SPLIT_METADATA_PATH.exists():

        raise FileNotFoundError(
            "Split metadata is missing. "
            "Run validate_patient_split_v3 first."
        )

    with open(
        SPLIT_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if not metadata.get("reproducibility_passed"):

        raise ValueError(
            "Split reproducibility validation failed."
        )

    if metadata["dataset"] != DATASET_NAME:

        raise ValueError(
            "Dataset name does not match metadata."
        )

    if metadata["feature_columns"] != list(
        FEATURE_COLUMNS
    ):

        raise ValueError(
            "Feature configuration has changed."
        )

    return metadata


# ============================================================
# VERIFY DATASET INTEGRITY
# ============================================================

def verify_dataset_integrity(df, metadata):

    print("\nDATASET INTEGRITY VALIDATION")
    print("=" * 60)

    required_columns = [
        "subject_id",
        "stay_id",
        TARGET_COLUMN,
        *FEATURE_COLUMNS
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[
        ["subject_id", "stay_id", TARGET_COLUMN]
    ].isna().any().any():

        raise ValueError(
            "Missing identifiers or targets."
        )

    if df["stay_id"].duplicated().any():

        raise ValueError(
            "Duplicate ICU stay IDs detected."
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():

        raise ValueError(
            "Invalid mortality targets detected."
        )

    current_hash = generate_dataset_fingerprint(
        df
    )

    expected_hash = metadata["dataset_sha256"]

    print("Expected SHA256:", expected_hash)

    print("Current SHA256: ", current_hash)

    if current_hash != expected_hash:

        raise ValueError(
            "Dataset fingerprint mismatch. "
            "Dataset contents or serialization "
            "may have changed."
        )

    print("Dataset fingerprint: PASSED")

    return current_hash


# ============================================================
# LOAD AND VERIFY SAVED SPLIT MANIFEST
# ============================================================

def load_split_manifest(metadata):

    print("\nSPLIT MANIFEST VALIDATION")
    print("=" * 60)

    if not SPLIT_MANIFEST_PATH.exists():

        raise FileNotFoundError(
            "Split manifest is missing. "
            "Run validate_patient_split_v3 first."
        )

    manifest_hash = calculate_file_hash(
        SPLIT_MANIFEST_PATH
    )

    if manifest_hash != metadata["manifest_sha256"]:

        raise ValueError(
            "Split manifest fingerprint mismatch."
        )

    manifest = pd.read_csv(
        SPLIT_MANIFEST_PATH,
        dtype={
            "subject_id": "int64",
            "stay_id": "int64",
            "split": "string"
        }
    )

    required_columns = {
        "subject_id",
        "stay_id",
        "split"
    }

    if not required_columns.issubset(
        manifest.columns
    ):

        raise ValueError(
            "Invalid split manifest columns."
        )

    if manifest[
        ["subject_id", "stay_id", "split"]
    ].isna().any().any():

        raise ValueError(
            "Missing values in split manifest."
        )

    if manifest["stay_id"].duplicated().any():

        raise ValueError(
            "Duplicate ICU stays in manifest."
        )

    valid_splits = {
        "training",
        "validation",
        "testing"
    }

    if set(manifest["split"]) != valid_splits:

        raise ValueError(
            "Invalid or missing split categories."
        )

    print("Manifest fingerprint: PASSED")

    print(f"Manifest records: {len(manifest):,}")

    return manifest, manifest_hash


# ============================================================
# PREPARE DATA USING SAVED SPLITS
# ============================================================

def prepare_saved_splits(df, manifest):

    print("\nPREPARING SAVED DATASET SPLITS")
    print("=" * 60)

    merged = df.merge(

        manifest[
            ["subject_id", "stay_id", "split"]
        ],

        on=["subject_id", "stay_id"],

        how="outer",

        validate="one_to_one",

        indicator=True
    )

    if not (merged["_merge"] == "both").all():

        raise ValueError(
            "Dataset and manifest coverage mismatch."
        )

    merged = merged.drop(
        columns=["_merge"]
    )

    for column in FEATURE_COLUMNS:

        merged[column] = pd.to_numeric(
            merged[column],
            errors="coerce"
        )

    merged = merged.sort_values(
        ["subject_id", "stay_id"]
    ).reset_index(drop=True)

    train_df = merged[
        merged["split"] == "training"
    ].copy()

    val_df = merged[
        merged["split"] == "validation"
    ].copy()

    test_df = merged[
        merged["split"] == "testing"
    ].copy()

    return train_df, val_df, test_df


# ============================================================
# VALIDATE PATIENT SEPARATION
# ============================================================

def validate_splits(
    original_df,
    train_df,
    val_df,
    test_df
):

    print("\nPATIENT SEPARATION VALIDATION")
    print("=" * 60)

    train_patients = set(
        train_df[GROUP_COLUMN]
    )

    val_patients = set(
        val_df[GROUP_COLUMN]
    )

    test_patients = set(
        test_df[GROUP_COLUMN]
    )

    overlaps = {

        "train_validation":
            len(train_patients & val_patients),

        "train_test":
            len(train_patients & test_patients),

        "validation_test":
            len(val_patients & test_patients)
    }

    for name, count in overlaps.items():

        print(f"{name}: {count}")

        if count != 0:

            raise ValueError(
                f"Patient leakage detected: {name}"
            )

    combined = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )

    if len(combined) != len(original_df):

        raise ValueError(
            "Dataset coverage mismatch."
        )

    if combined["stay_id"].duplicated().any():

        raise ValueError(
            "ICU stay overlap detected."
        )

    if set(combined["stay_id"]) != set(
        original_df["stay_id"]
    ):

        raise ValueError(
            "Original ICU stays do not match."
        )

    for name, split_df in [

        ("Training", train_df),

        ("Validation", val_df),

        ("Testing", test_df)
    ]:

        if split_df[TARGET_COLUMN].nunique() != 2:

            raise ValueError(
                f"{name} does not contain both classes."
            )

    print("Patient separation: PASSED")

    print("Dataset coverage: PASSED")

    return overlaps


# ============================================================
# CREATE SPLIT SUMMARY
# ============================================================

def create_split_summary(
    train_df,
    val_df,
    test_df
):

    rows = []

    for name, df in [

        ("training", train_df),

        ("validation", val_df),

        ("testing", test_df)
    ]:

        rows.append({

            "split": name,

            "icu_stays": len(df),

            "unique_patients": int(
                df[GROUP_COLUMN].nunique()
            ),

            "mortality_cases": int(
                df[TARGET_COLUMN].sum()
            ),

            "mortality_rate_percentage": round(
                df[TARGET_COLUMN].mean() * 100,
                4
            )
        })

    summary = pd.DataFrame(rows)

    print("\nDATASET SPLIT SUMMARY")
    print("=" * 60)

    print(summary.to_string(index=False))

    return summary


# ============================================================
# VALIDATION METRICS
# ============================================================

def evaluate_validation(model, X_val, y_val):

    positive_class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X_val
    )[:, positive_class_index]

    return {

        "roc_auc": float(
            roc_auc_score(
                y_val,
                probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_val,
                probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_val,
                probabilities
            )
        )
    }


# ============================================================
# CREATE UNIQUE EXPERIMENT DIRECTORY
# ============================================================

def create_experiment_directory():

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    experiment_id = (
        f"{EXPERIMENT_VERSION}_"
        f"{timestamp}_"
        f"{uuid4().hex[:8]}"
    )

    experiment_path = (
        EXPERIMENT_DIR / experiment_id
    )

    experiment_path.mkdir(
        parents=True,
        exist_ok=False
    )

    return experiment_id, experiment_path


# ============================================================
# CAPTURE SOFTWARE ENVIRONMENT
# ============================================================

def save_environment(experiment_path):

    requirements_path = (
        experiment_path / "requirements_snapshot.txt"
    )

    result = subprocess.run(

        [
            sys.executable,
            "-m",
            "pip",
            "freeze"
        ],

        capture_output=True,

        text=True,

        check=True
    )

    requirements_path.write_text(
        result.stdout,
        encoding="utf-8"
    )

    return {

        "python": platform.python_version(),

        "operating_system": platform.platform(),

        "numpy": np.__version__,

        "pandas": pd.__version__,

        "scikit_learn": sklearn.__version__,

        "sqlalchemy": sqlalchemy.__version__,

        "joblib": joblib.__version__,

        "requirements_sha256":
            calculate_file_hash(requirements_path)
    }


# ============================================================
# CAPTURE SOURCE CODE FINGERPRINTS
# ============================================================

def get_source_code_hashes():

    ml_directory = Path(__file__).resolve().parent

    source_files = [

        ml_directory / "train_v3_1.py",

        ml_directory / "experiment_config.py",

        ml_directory / "preprocessing_v3.py"
    ]

    return {

        path.name: calculate_file_hash(path)

        for path in source_files
    }


# ============================================================
# TRAIN REPRODUCIBLE EXPERIMENT
# ============================================================

def train_models():

    print("\nMIMIC-IV V3.1 REPRODUCIBLE TRAINING")
    print("=" * 60)

    started_at = datetime.now(timezone.utc)

    # Load and validate data
    df = load_data()

    split_metadata = load_split_metadata()

    dataset_hash = verify_dataset_integrity(
        df,
        split_metadata
    )

    manifest, manifest_hash = load_split_manifest(
        split_metadata
    )

    train_df, val_df, test_df = (
        prepare_saved_splits(
            df,
            manifest
        )
    )

    overlaps = validate_splits(
        df,
        train_df,
        val_df,
        test_df
    )

    split_summary = create_split_summary(
        train_df,
        val_df,
        test_df
    )

    # Prepare training and validation inputs
    X_train = train_df[list(FEATURE_COLUMNS)]

    y_train = train_df[TARGET_COLUMN].astype(int)

    X_val = val_df[list(FEATURE_COLUMNS)]

    y_val = val_df[TARGET_COLUMN].astype(int)

    # Test set is not used for model training
    # or model selection.

    experiment_id, experiment_path = (
        create_experiment_directory()
    )

    environment = save_environment(
        experiment_path
    )

    source_hashes = get_source_code_hashes()

    split_summary.to_csv(

        experiment_path / "split_summary.csv",

        index=False
    )

    # Configure models
    classifiers = {

        "logistic_regression":
            LogisticRegression(
                **LOGISTIC_REGRESSION_PARAMS
            ),

        "random_forest":
            RandomForestClassifier(
                **RANDOM_FOREST_PARAMS
            )
    }

    results = {}

    model_artifacts = {}

    for name, classifier in classifiers.items():

        print(f"\nTRAINING: {name}")
        print("-" * 60)

        start_time = time.perf_counter()

        pipeline = Pipeline([

            (
                "preprocessor",
                create_preprocessor()
            ),

            (
                "classifier",
                classifier
            )
        ])

        pipeline.fit(
            X_train,
            y_train
        )

        training_seconds = (
            time.perf_counter() - start_time
        )

        metrics = evaluate_validation(
            pipeline,
            X_val,
            y_val
        )

        results[name] = metrics

        model_path = (
            experiment_path / f"{name}.joblib"
        )

        joblib.dump(
            pipeline,
            model_path
        )

        model_artifacts[name] = {

            "filename": model_path.name,

            "sha256": calculate_file_hash(
                model_path
            ),

            "training_seconds": round(
                training_seconds,
                4
            ),

            "parameters": classifier.get_params(),

            "validation_metrics": metrics
        }

        print("Validation metrics:", metrics)

        print(
            "Training seconds:",
            round(training_seconds, 2)
        )

        print("Model saved:", model_path)

    # Compare models
    comparison = pd.DataFrame(results).T

    comparison.index.name = "model"

    comparison.to_csv(

        experiment_path /
        "validation_comparison.csv"
    )

    best_model = comparison[
        MODEL_SELECTION_METRIC
    ].idxmax()

    print("\nVALIDATION COMPARISON")
    print("=" * 60)

    print(comparison.round(4).to_string())

    print("\nSelected model:", best_model)

    # Save complete experiment metadata
    metadata = {

        "experiment_id": experiment_id,

        "experiment_version": EXPERIMENT_VERSION,

        "started_at": started_at.isoformat(),

        "completed_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": DATASET_NAME,

        "dataset_sha256": dataset_hash,

        "split_manifest_sha256": manifest_hash,

        "split_method": "saved_patient_level_manifest",

        "group_column": GROUP_COLUMN,

        "target_column": TARGET_COLUMN,

        "observation_window_hours":
            OBSERVATION_WINDOW_HOURS,

        "feature_columns": list(FEATURE_COLUMNS),

        "feature_count": len(FEATURE_COLUMNS),

        "random_state": RANDOM_STATE,

        "split_configuration": {

            "test_size":
                split_metadata["test_size"],

            "validation_size_within_development":
                split_metadata[
                    "validation_size_within_development"
                ],

            "test_random_state":
                split_metadata["test_random_state"],

            "validation_random_state":
                split_metadata["validation_random_state"]
        },

        "patient_overlap": overlaps,

        "split_summary": split_summary.to_dict(
            orient="records"
        ),

        "environment": environment,

        "source_code_sha256": source_hashes,

        "model_artifacts": model_artifacts,

        "model_selection_metric":
            MODEL_SELECTION_METRIC,

        "selected_model": best_model,

        "selected_model_filename":
            model_artifacts[best_model]["filename"],

        "test_set_used_for_model_selection": False,

        "test_set_evaluated_in_this_experiment": False,

        "classification_threshold": None,

        "clinical_deployment_validated": False,

        "limitations": [

            "The experiment uses a reconstructed "
            "patient-level split manifest.",

            "Original V3 training membership "
            "was not independently verified.",

            "The dataset has been used in previous "
            "research experiments.",

            "A new classification threshold must "
            "be selected using validation data.",

            "External clinical validation has "
            "not been performed."
        ]
    }

    metadata_path = (
        experiment_path /
        "experiment_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("V3.1 EXPERIMENT COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("Experiment ID:", experiment_id)

    print("Selected model:", best_model)

    print("Experiment directory:", experiment_path)

    print("Metadata saved:", metadata_path)

    print("Existing V3 models remain unchanged.")

    print("Test set reserved for evaluation.")


if __name__ == "__main__":

    train_models()
