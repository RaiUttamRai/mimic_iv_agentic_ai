
import json
import hashlib

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve
)

from app.ml.experiment_config import (
    EXPERIMENT_DIR
)

from app.ml.preprocessing_v3 import (
    FEATURE_COLUMNS
)

from app.ml.train_v3_1 import (
    load_data,
    load_split_metadata,
    verify_dataset_integrity,
    load_split_manifest,
    prepare_saved_splits,
    validate_splits
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"

EXPERIMENT_PATH = EXPERIMENT_DIR / EXPERIMENT_ID

MODEL_NAME = "random_forest"

METADATA_PATH = (
    EXPERIMENT_PATH / "experiment_metadata.json"
)

OUTPUT_DIR = (
    EXPERIMENT_PATH / "threshold_optimization"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEFAULT_THRESHOLD = 0.50

PREVIOUS_V3_THRESHOLD = 0.185

TARGET_RECALL = 0.80


# ============================================================
# FILE FINGERPRINT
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
# LOAD EXPERIMENT METADATA
# ============================================================

def load_experiment_metadata():

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# LOAD VERIFIED RANDOM FOREST MODEL
# ============================================================

def load_model(metadata):

    artifact = metadata[
        "model_artifacts"
    ][MODEL_NAME]

    model_path = (
        EXPERIMENT_PATH / artifact["filename"]
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    current_hash = calculate_file_hash(
        model_path
    )

    if current_hash != artifact["sha256"]:

        raise ValueError(
            "Model fingerprint mismatch."
        )

    print("\nMODEL VALIDATION")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)
    print("Model:", MODEL_NAME)
    print("Model fingerprint: PASSED")

    return joblib.load(model_path)


# ============================================================
# LOAD VALIDATION DATASET
# ============================================================

def load_validation_dataset(metadata):

    df = load_data()

    split_metadata = load_split_metadata()

    dataset_hash = verify_dataset_integrity(
        df,
        split_metadata
    )

    manifest, manifest_hash = load_split_manifest(
        split_metadata
    )

    if dataset_hash != metadata["dataset_sha256"]:

        raise ValueError(
            "Dataset does not match experiment."
        )

    if (
        manifest_hash
        != metadata["split_manifest_sha256"]
    ):

        raise ValueError(
            "Manifest does not match experiment."
        )

    train_df, val_df, test_df = (
        prepare_saved_splits(
            df,
            manifest
        )
    )

    validate_splits(
        df,
        train_df,
        val_df,
        test_df
    )

    X_val = val_df[
        list(FEATURE_COLUMNS)
    ]

    y_val = val_df[
        "mortality_target"
    ].astype(int)

    print("\nVALIDATION DATASET")
    print("=" * 60)

    print(f"ICU stays: {len(X_val):,}")

    print(
        f"Mortality cases: {int(y_val.sum()):,}"
    )

    print(
        f"Survival cases: "
        f"{int((y_val == 0).sum()):,}"
    )

    return X_val, y_val


# ============================================================
# EVALUATE ONE THRESHOLD
# ============================================================

def evaluate_threshold(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0.0
    )

    return {

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f2_score": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions
            )
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp)
    }


# ============================================================
# GENERATE THRESHOLD SEARCH RESULTS
# ============================================================

def search_thresholds(
    y_true,
    probabilities
):

    print("\nTHRESHOLD SEARCH")
    print("=" * 60)

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    # The final precision-recall point
    # does not have a corresponding threshold.

    precision = precision[:-1]

    recall = recall[:-1]

    # Derive confusion matrix counts
    # for every candidate threshold.

    total_positive = int(
        np.sum(y_true == 1)
    )

    total_negative = int(
        np.sum(y_true == 0)
    )

    tp = np.rint(
        recall * total_positive
    ).astype(int)

    fn = total_positive - tp

    fp = np.rint(

        np.divide(
            tp,
            precision,
            out=np.zeros_like(precision),
            where=precision > 0
        ) - tp

    ).astype(int)

    # Correct counts at thresholds where
    # precision is zero using sorted probabilities.

    negative_probabilities = np.sort(
        probabilities[
            np.asarray(y_true) == 0
        ]
    )

    fp = total_negative - np.searchsorted(
        negative_probabilities,
        thresholds,
        side="left"
    )

    tn = total_negative - fp

    specificity = tn / total_negative

    accuracy = (
        tp + tn
    ) / (
        total_positive + total_negative
    )

    f1 = np.divide(

        2 * precision * recall,

        precision + recall,

        out=np.zeros_like(precision),

        where=(precision + recall) > 0
    )

    f2 = np.divide(

        5 * precision * recall,

        4 * precision + recall,

        out=np.zeros_like(precision),

        where=(4 * precision + recall) > 0
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    results = pd.DataFrame({

        "threshold": thresholds,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "specificity": specificity,

        "f1_score": f1,

        "f2_score": f2,

        "balanced_accuracy":
            balanced_accuracy,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "true_positives": tp
    })

    print(
        f"Candidate thresholds: {len(results):,}"
    )

    return results


# ============================================================
# SELECT CANDIDATE THRESHOLDS
# ============================================================

def select_thresholds(results):

    # If scores are tied, prefer the
    # higher threshold.

    best_f1 = results.sort_values(

        ["f1_score", "threshold"],

        ascending=[False, False]

    ).iloc[0]

    best_f2 = results.sort_values(

        ["f2_score", "threshold"],

        ascending=[False, False]

    ).iloc[0]

    best_balanced = results.sort_values(

        ["balanced_accuracy", "threshold"],

        ascending=[False, False]

    ).iloc[0]

    recall_candidates = results[

        results["recall"] >= TARGET_RECALL
    ]

    selected = {

        "default_0_50":
            DEFAULT_THRESHOLD,

        "previous_v3_0_185":
            PREVIOUS_V3_THRESHOLD,

        "maximum_f1":
            float(best_f1["threshold"]),

        "maximum_f2":
            float(best_f2["threshold"]),

        "maximum_balanced_accuracy":
            float(best_balanced["threshold"])
    }

    if not recall_candidates.empty:

        best_recall = (
            recall_candidates.sort_values(

                ["specificity", "threshold"],

                ascending=[False, False]

            ).iloc[0]
        )

        selected["target_recall_80"] = float(
            best_recall["threshold"]
        )

    return selected


# ============================================================
# COMPARE SELECTED THRESHOLDS
# ============================================================

def compare_thresholds(
    y_val,
    probabilities,
    selected
):

    comparison = []

    for strategy, threshold in selected.items():

        metrics = evaluate_threshold(

            y_val,

            probabilities,

            threshold
        )

        metrics["strategy"] = strategy

        comparison.append(metrics)

    return pd.DataFrame(comparison)


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    metadata,
    search_results,
    comparison
):

    search_path = (
        OUTPUT_DIR /
        "threshold_search_results.csv"
    )

    comparison_path = (
        OUTPUT_DIR /
        "threshold_comparison.csv"
    )

    metadata_path = (
        OUTPUT_DIR /
        "threshold_metadata.json"
    )

    search_results.to_csv(
        search_path,
        index=False
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    report = {

        "experiment_id": EXPERIMENT_ID,

        "model_name": MODEL_NAME,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_sha256":
            metadata["dataset_sha256"],

        "split_manifest_sha256":
            metadata["split_manifest_sha256"],

        "model_sha256":
            metadata["model_artifacts"][
                MODEL_NAME
            ]["sha256"],

        "evaluation_split": "validation",

        "candidate_thresholds":
            len(search_results),

        "target_recall": TARGET_RECALL,

        "probability_calibration":
            "uncalibrated",

        "final_threshold_selected": False,

        "test_set_evaluated": False,

        "threshold_comparison":
            comparison.to_dict(
                orient="records"
            ),

        "limitations": [

            "Thresholds were evaluated on "
            "development validation data.",

            "The recall target is exploratory "
            "and not clinically established.",

            "Thresholds must be reassessed "
            "after probability calibration.",

            "The model is not validated "
            "for clinical deployment."
        ]
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nSAVED RESULTS")
    print("=" * 60)

    print("Threshold search:", search_path)

    print("Comparison:", comparison_path)

    print("Metadata:", metadata_path)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 THRESHOLD OPTIMIZATION"
    )

    print("=" * 60)

    metadata = load_experiment_metadata()

    model = load_model(metadata)

    X_val, y_val = load_validation_dataset(
        metadata
    )

    class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X_val
    )[:, class_index]

    if not np.all(np.isfinite(probabilities)):

        raise ValueError(
            "Non-finite prediction probabilities."
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ValueError(
            "Invalid prediction probabilities."
        )

    search_results = search_thresholds(

        y_val,

        probabilities
    )

    selected = select_thresholds(
        search_results
    )

    comparison = compare_thresholds(

        y_val,

        probabilities,

        selected
    )

    display_columns = [

        "strategy",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "f2_score",
        "balanced_accuracy"
    ]

    print("\nTHRESHOLD PERFORMANCE COMPARISON")
    print("=" * 60)

    print(

        comparison[
            display_columns
        ].round(4).to_string(index=False)
    )

    confusion_columns = [

        "strategy",
        "threshold",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives"
    ]

    print("\nCONFUSION MATRIX COMPARISON")
    print("=" * 60)

    print(

        comparison[
            confusion_columns
        ].round(4).to_string(index=False)
    )

    save_results(

        metadata,

        search_results,

        comparison
    )

    print("\n" + "=" * 60)

    print(
        "THRESHOLD OPTIMIZATION COMPLETED"
    )

    print("=" * 60)

    print(
        "Final threshold remains provisional."
    )

    print(
        "Test set remains excluded "
        "from prediction evaluation."
    )


if __name__ == "__main__":

    main()
