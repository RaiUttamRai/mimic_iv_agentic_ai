
import json
import hashlib
from pathlib import Path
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
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve
)

from app.ml.threshold_optimization_v3_1 import (
    EXPERIMENT_ID,
    EXPERIMENT_PATH,
    calculate_file_hash
)

from app.ml.discrimination_evaluation_v3_1 import (
    load_predictions
)

from app.ml.preprocessing_v3 import (
    FEATURE_COLUMNS
)

from scripts.validate_patient_split_v3 import (
    load_data,
    generate_dataset_fingerprint
)


# ============================================================
# CONFIGURATION
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[2]

VALIDATION_DIR = (
    BACKEND_DIR / "outputs" / "validation"
)

MODEL_PATH = (
    EXPERIMENT_PATH / "random_forest.joblib"
)

THRESHOLD_DIR = (
    EXPERIMENT_PATH / "threshold_optimization"
)

CALIBRATION_DIR = (
    EXPERIMENT_PATH / "probability_calibration"
)

OUTPUT_DIR = (
    EXPERIMENT_PATH / "final_threshold_selection"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONFIG_PATH = (
    OUTPUT_DIR / "final_threshold_config.json"
)

SELECTED_MODEL = "random_forest"

SELECTED_METHOD = "uncalibrated"

SELECTED_STRATEGY = "maximum_f2"

BETA = 2.0

TOLERANCE = 1e-10

EXPECTED_VALIDATION_STAYS = 10186

EXPECTED_VALIDATION_MORTALITY = 1091


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required metadata file not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def collect_hashes(value):

    """
    Collect SHA256 strings from nested metadata.

    Used to accommodate different metadata layouts.
    """

    hashes = set()

    if isinstance(value, dict):

        for item in value.values():

            hashes.update(
                collect_hashes(item)
            )

    elif isinstance(value, list):

        for item in value:

            hashes.update(
                collect_hashes(item)
            )

    elif isinstance(value, str):

        if (
            len(value) == 64
            and all(
                character in "0123456789abcdef"
                for character in value.lower()
            )
        ):

            hashes.add(
                value.lower()
            )

    return hashes


# ============================================================
# MODEL INTEGRITY VALIDATION
# ============================================================

def validate_model():

    print("\nMODEL INTEGRITY VALIDATION")
    print("=" * 60)

    metadata_path = (
        EXPERIMENT_PATH /
        "experiment_metadata.json"
    )

    metadata = load_json(
        metadata_path
    )

    if metadata["experiment_id"] != EXPERIMENT_ID:

        raise ValueError(
            "Experiment identifier mismatch."
        )

    if metadata["selected_model"] != SELECTED_MODEL:

        raise ValueError(
            "Random Forest is not the selected model."
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model_hash = calculate_file_hash(
        MODEL_PATH
    )

    recorded_hashes = collect_hashes(
        metadata
    )

    if model_hash.lower() not in recorded_hashes:

        raise ValueError(
            "Model fingerprint does not match "
            "the recorded experiment fingerprints."
        )

    print("Experiment:", EXPERIMENT_ID)

    print("Selected model:", SELECTED_MODEL)

    print("Model fingerprint: PASSED")

    print("Model SHA256:", model_hash)

    return metadata, model_hash


# ============================================================
# CALIBRATION VALIDATION
# ============================================================

def validate_calibration():

    print("\nCALIBRATION METHOD VALIDATION")
    print("=" * 60)

    metadata_path = (
        CALIBRATION_DIR /
        "probability_calibration_metadata.json"
    )

    metadata = load_json(
        metadata_path
    )

    if metadata["experiment_id"] != EXPERIMENT_ID:

        raise ValueError(
            "Calibration experiment mismatch."
        )

    if metadata["selected_method"] != SELECTED_METHOD:

        raise ValueError(
            "Unexpected selected calibration method."
        )

    if metadata["calibration_dataset"] != "validation":

        raise ValueError(
            "Calibration was not developed "
            "on the validation dataset."
        )

    if metadata["test_set_evaluated"]:

        raise ValueError(
            "Unexpected test evaluation status."
        )

    print(
        "Selected probability method:",
        metadata["selected_method"]
    )

    print("Calibration selection: PASSED")

    return metadata


# ============================================================
# DATASET AND MANIFEST VALIDATION
# ============================================================

def validate_dataset_and_manifest(
    experiment_metadata,
    calibration_metadata
):

    print("\nDATASET AND MANIFEST VALIDATION")
    print("=" * 60)

    split_metadata_path = (
        VALIDATION_DIR /
        "v3_split_metadata.json"
    )

    manifest_path = (
        VALIDATION_DIR /
        "v3_candidate_split_manifest.csv"
    )

    split_metadata = load_json(
        split_metadata_path
    )

    # Read the dataset for integrity checking.
    # No test-set prediction is performed.

    df = load_data()

    current_dataset_hash = (
        generate_dataset_fingerprint(df)
    )

    expected_dataset_hash = (
        split_metadata["dataset_sha256"]
    )

    if current_dataset_hash != expected_dataset_hash:

        raise ValueError(
            "Dataset fingerprint mismatch."
        )

    if (
        current_dataset_hash
        != experiment_metadata["dataset_sha256"]
    ):

        raise ValueError(
            "Training dataset fingerprint mismatch."
        )

    if (
        current_dataset_hash
        != calibration_metadata["dataset_sha256"]
    ):

        raise ValueError(
            "Calibration dataset fingerprint mismatch."
        )

    print("Dataset fingerprint: PASSED")

    current_manifest_hash = (
        calculate_file_hash(manifest_path)
    )

    if (
        current_manifest_hash
        != split_metadata["manifest_sha256"]
    ):

        raise ValueError(
            "Saved manifest fingerprint mismatch."
        )

    if (
        current_manifest_hash
        != experiment_metadata["split_manifest_sha256"]
    ):

        raise ValueError(
            "Training manifest fingerprint mismatch."
        )

    if (
        current_manifest_hash
        != calibration_metadata["split_manifest_sha256"]
    ):

        raise ValueError(
            "Calibration manifest fingerprint mismatch."
        )

    print("Manifest fingerprint: PASSED")

    manifest = pd.read_csv(
        manifest_path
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
            "Required manifest columns are missing."
        )

    if manifest[
        ["subject_id", "stay_id", "split"]
    ].isna().any().any():

        raise ValueError(
            "Missing manifest identifiers."
        )

    if manifest["stay_id"].duplicated().any():

        raise ValueError(
            "Duplicate stay identifiers in manifest."
        )

    if set(manifest["split"].unique()) != {
        "training",
        "validation",
        "testing"
    }:

        raise ValueError(
            "Unexpected dataset split names."
        )

    if (
        manifest.groupby("subject_id")["split"]
        .nunique().max() > 1
    ):

        raise ValueError(
            "Patient overlap detected."
        )

    print("Patient separation: PASSED")

    merged = df.merge(

        manifest,

        on=[
            "subject_id",
            "stay_id"
        ],

        how="outer",

        validate="one_to_one",

        indicator=True
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            "Dataset and manifest coverage mismatch."
        )

    if len(merged) != len(df):

        raise ValueError(
            "Dataset coverage mismatch."
        )

    print("Dataset coverage: PASSED")

    # Retain validation records only.

    validation_df = merged.loc[
        merged["split"] == "validation"
    ].copy()

    validation_df = validation_df.sort_values(
        ["subject_id", "stay_id"]
    ).reset_index(drop=True)

    if len(validation_df) != EXPECTED_VALIDATION_STAYS:

        raise ValueError(
            "Unexpected validation dataset size."
        )

    if (
        validation_df["mortality_target"].sum()
        != EXPECTED_VALIDATION_MORTALITY
    ):

        raise ValueError(
            "Unexpected validation mortality count."
        )

    print(
        f"Validation ICU stays: "
        f"{len(validation_df):,}"
    )

    print(
        f"Validation patients: "
        f"{validation_df['subject_id'].nunique():,}"
    )

    return (
        validation_df,
        current_dataset_hash,
        current_manifest_hash
    )


# ============================================================
# VALIDATION PREDICTION VERIFICATION
# ============================================================

def validate_predictions(
    validation_df,
    model_hash
):

    print("\nVALIDATION PREDICTION VERIFICATION")
    print("=" * 60)

    metadata, saved_targets, predictions = (
        load_predictions()
    )

    saved_probabilities = np.asarray(
        predictions[SELECTED_METHOD],
        dtype=float
    )

    if calculate_file_hash(MODEL_PATH) != model_hash:

        raise ValueError(
            "Model changed after integrity validation."
        )

    # Load only a trusted, locally trained model.

    model = joblib.load(
        MODEL_PATH
    )

    X_val = validation_df[
        list(FEATURE_COLUMNS)
    ].copy()

    for column in FEATURE_COLUMNS:

        X_val[column] = pd.to_numeric(

            X_val[column],

            errors="coerce"
        )

    y_val = validation_df[
        "mortality_target"
    ].astype(int).to_numpy()

    classes = list(
        model.classes_
    )

    if set(classes) != {0, 1}:

        raise ValueError(
            "Unexpected classifier classes."
        )

    positive_index = classes.index(1)

    # Predict exclusively on validation records.

    current_probabilities = model.predict_proba(
        X_val
    )[:, positive_index]

    if not np.all(
        np.isfinite(current_probabilities)
    ):

        raise ValueError(
            "Non-finite validation probabilities."
        )

    if np.any(
        (current_probabilities < 0)
        | (current_probabilities > 1)
    ):

        raise ValueError(
            "Invalid probability values."
        )

    if len(saved_targets) != len(y_val):

        raise ValueError(
            "Saved validation prediction count mismatch."
        )

    # Verify the saved prediction population.
    # Compare probabilities within each target class
    # so that different row ordering is permitted.

    for target_class in [0, 1]:

        previous = np.sort(

            saved_probabilities[
                saved_targets == target_class
            ]
        )

        current = np.sort(

            current_probabilities[
                y_val == target_class
            ]
        )

        if previous.shape != current.shape:

            raise ValueError(
                "Prediction population mismatch."
            )

        if not np.allclose(

            previous,

            current,

            atol=TOLERANCE,

            rtol=0

        ):

            raise ValueError(
                "Saved and current validation "
                "probabilities do not match."
            )

    print("Validation prediction comparison: PASSED")

    print("Positive classifier class: 1")

    print(
        f"Validation predictions: "
        f"{len(current_probabilities):,}"
    )

    return (
        y_val,
        current_probabilities,
        metadata
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predicted = (

        probabilities >= threshold

    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predicted,

        labels=[0, 1]

    ).ravel()

    specificity = (

        tn / (tn + fp)

        if tn + fp > 0

        else 0.0
    )

    negative_predictive_value = (

        tn / (tn + fn)

        if tn + fn > 0

        else 0.0
    )

    return {

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predicted)
        ),

        "precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "specificity": float(
            specificity
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "f2_score": float(
            fbeta_score(
                y_true,
                predicted,
                beta=BETA,
                zero_division=0
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predicted
            )
        ),

        "negative_predictive_value": float(
            negative_predictive_value
        ),

        "false_positive_rate": float(
            1 - specificity
        ),

        "false_negative_rate": float(
            fn / (fn + tp)
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "predicted_positive_cases": int(
            tp + fp
        ),

        "predicted_negative_cases": int(
            tn + fn
        ),

        "alert_rate": float(
            (tp + fp) / len(y_true)
        )
    }


# ============================================================
# MAXIMUM F2 THRESHOLD SELECTION
# ============================================================

def select_maximum_f2(
    y_true,
    probabilities
):

    print("\nMAXIMUM F2 THRESHOLD SELECTION")
    print("=" * 60)

    precision, recall, thresholds = (
        precision_recall_curve(

            y_true,

            probabilities
        )
    )

    # The last precision-recall point
    # has no corresponding threshold.

    precision = precision[:-1]

    recall = recall[:-1]

    beta_squared = BETA ** 2

    denominator = (

        beta_squared * precision

        + recall
    )

    f2_scores = np.divide(

        (1 + beta_squared)
        * precision
        * recall,

        denominator,

        out=np.zeros_like(
            denominator,
            dtype=float
        ),

        where=denominator > 0
    )

    maximum_f2 = np.max(
        f2_scores
    )

    # If multiple thresholds achieve the same
    # maximum F2, select the highest threshold
    # to avoid unnecessary additional alerts.

    best_indices = np.flatnonzero(

        np.isclose(

            f2_scores,

            maximum_f2,

            atol=1e-12,

            rtol=0
        )
    )

    best_index = best_indices[-1]

    selected_threshold = float(

        thresholds[best_index]
    )

    if not 0 <= selected_threshold <= 1:

        raise ValueError(
            "Selected threshold is outside [0, 1]."
        )

    metrics = calculate_metrics(

        y_true,

        probabilities,

        selected_threshold
    )

    if not np.isclose(

        metrics["f2_score"],

        maximum_f2,

        atol=1e-12,

        rtol=0

    ):

        raise ValueError(
            "Selected threshold does not reproduce "
            "the maximum F2 score."
        )

    print(
        f"Candidate thresholds: "
        f"{len(thresholds):,}"
    )

    print(
        f"Maximum F2 candidates: "
        f"{len(best_indices):,}"
    )

    print(
        f"Selected threshold (full precision): "
        f"{selected_threshold!r}"
    )

    print(
        f"Selected threshold (display): "
        f"{selected_threshold:.4f}"
    )

    print(
        f"Maximum F2 score: "
        f"{metrics['f2_score']:.8f}"
    )

    search_table = pd.DataFrame({

        "threshold": thresholds,

        "precision": precision,

        "recall": recall,

        "f2_score": f2_scores
    })

    return (
        selected_threshold,
        metrics,
        search_table
    )


# ============================================================
# PREVIOUS OPTIMISATION COMPARISON
# ============================================================

def validate_previous_optimization(
    selected_threshold,
    metrics
):

    print("\nPREVIOUS OPTIMISATION COMPARISON")
    print("=" * 60)

    comparison_path = (

        THRESHOLD_DIR /
        "threshold_comparison.csv"
    )

    comparison = pd.read_csv(
        comparison_path
    )

    selected_row = comparison.loc[

        comparison["strategy"]
        == SELECTED_STRATEGY
    ]

    if len(selected_row) != 1:

        raise ValueError(
            "Expected exactly one Maximum F2 result."
        )

    previous = selected_row.iloc[0]

    previous_threshold = float(
        previous["threshold"]
    )

    if not np.isclose(

        selected_threshold,

        previous_threshold,

        atol=1e-10,

        rtol=0

    ):

        raise ValueError(

            "Selected threshold differs from the "
            "previous optimisation result. "
            "Check full-precision CSV values and "
            "the previous tie-breaking strategy."
        )

    print("Threshold consistency: PASSED")

    metric_names = [

        "accuracy",

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy"
    ]

    for name in metric_names:

        if not np.isclose(

            metrics[name],

            float(previous[name]),

            atol=1e-8,

            rtol=0

        ):

            raise ValueError(
                f"Previous metric mismatch: {name}"
            )

        print(f"{name}: PASSED")

    # Check the confusion matrix against the
    # confirmed Phase 9.4.1 validation results.

    expected_counts = {

        "true_negatives": 6444,

        "false_positives": 2651,

        "false_negatives": 291,

        "true_positives": 800
    }

    for name, expected in expected_counts.items():

        if metrics[name] != expected:

            raise ValueError(

                f"{name} mismatch: "

                f"expected {expected}, "

                f"received {metrics[name]}"
            )

        print(f"{name}: PASSED")

    print(
        "Previous optimisation consistency: PASSED"
    )

    return calculate_file_hash(
        comparison_path
    )


# ============================================================
# PROBABILITY PERFORMANCE
# ============================================================

def calculate_probability_metrics(
    y_true,
    probabilities
):

    return {

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1]
            )
        ),

        "mortality_prevalence": float(
            np.mean(y_true)
        ),

        "mean_predicted_probability": float(
            np.mean(probabilities)
        )
    }


# ============================================================
# DISPLAY FINAL VALIDATION PERFORMANCE
# ============================================================

def display_results(
    metrics,
    probability_metrics
):

    print("\nFINAL VALIDATION PERFORMANCE")
    print("=" * 60)

    for name in [

        "accuracy",

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy",

        "negative_predictive_value",

        "alert_rate"
    ]:

        print(

            f"{name:<30}"

            f"{metrics[name]:.8f}"
        )

    print("\nCONFUSION MATRIX")
    print("=" * 60)

    matrix = pd.DataFrame(

        [

            [
                metrics["true_negatives"],
                metrics["false_positives"]
            ],

            [
                metrics["false_negatives"],
                metrics["true_positives"]
            ]
        ],

        index=[
            "Actual survival",
            "Actual mortality"
        ],

        columns=[
            "Predicted survival",
            "Predicted mortality"
        ]
    )

    print(matrix.to_string())

    print("\nPROBABILITY PERFORMANCE")
    print("=" * 60)

    for name, value in probability_metrics.items():

        print(

            f"{name:<30}"

            f"{value:.8f}"
        )


# ============================================================
# SAVE LOCKED THRESHOLD CONFIGURATION
# ============================================================

def save_final_configuration(

    selected_threshold,

    metrics,

    probability_metrics,

    search_table,

    validation_df,

    model_hash,

    dataset_hash,

    manifest_hash,

    comparison_hash,

    prediction_metadata
):

    print("\nSAVING FINAL THRESHOLD CONFIGURATION")
    print("=" * 60)

    configuration = {

        "configuration_version": "1.0",

        "experiment_version": "v3_1",

        "experiment_id": EXPERIMENT_ID,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration_status": "locked",

        "research_only": True,

        "clinical_validation_completed": False,

        "model": {

            "name": SELECTED_MODEL,

            "filename": MODEL_PATH.name,

            "sha256": model_hash,

            "probability_method": SELECTED_METHOD,

            "positive_class": 1,

            "feature_columns": list(
                FEATURE_COLUMNS
            ),

            "observation_window_hours": 24,

            "prediction_target":
                "In-hospital mortality"
        },

        "threshold": {

            "strategy": SELECTED_STRATEGY,

            "value": float(
                selected_threshold
            ),

            "display_value": round(
                selected_threshold,
                4
            ),

            "selection_metric": "f2_score",

            "beta": BETA,

            "classification_rule":
                "probability >= threshold",

            "selection_dataset": "validation",

            "tie_breaking":
                "Highest threshold among equal maximum F2 scores",

            "selection_rationale": (

                "Prioritise mortality detection by "
                "giving recall greater importance "
                "than precision while retaining "
                "a precision penalty."
            )
        },

        "dataset": {

            "name":
                "ml.mortality_features_v3_clean",

            "sha256": dataset_hash,

            "split_manifest_sha256":
                manifest_hash,

            "group_column": "subject_id",

            "validation_stays":
                len(validation_df),

            "validation_unique_patients": int(

                validation_df[
                    "subject_id"
                ].nunique()
            ),

            "validation_mortality_cases": int(

                validation_df[
                    "mortality_target"
                ].sum()
            )
        },

        "validation_classification_metrics":
            metrics,

        "validation_probability_metrics":
            probability_metrics,

        "source_artifacts": {

            "threshold_comparison_sha256":
                comparison_hash,

            "oof_predictions_sha256":
                prediction_metadata[
                    "oof_predictions_sha256"
                ]
        },

        "validation_checks": {

            "model_fingerprint_passed": True,

            "dataset_fingerprint_passed": True,

            "manifest_fingerprint_passed": True,

            "patient_separation_passed": True,

            "dataset_coverage_passed": True,

            "calibration_selection_passed": True,

            "prediction_comparison_passed": True,

            "maximum_f2_verified": True,

            "previous_optimization_verified": True
        },

        "evaluation_status": {

            "threshold_locked": True,

            "test_set_evaluated": False,

            "model_retrained": False,

            "existing_agentic_system_modified":
                False
        },

        "limitations": [

            "Threshold selected using internal "
            "development validation data.",

            "Maximum F2 prioritises recall but "
            "does not establish clinical utility.",

            "False-positive predictions may "
            "create substantial alert burden.",

            "The threshold is not clinically "
            "validated.",

            "The original V3 test dataset "
            "was previously evaluated.",

            "Future V3.1 test evaluation is "
            "retrospective internal evaluation.",

            "External and prospective validation "
            "remain necessary."
        ]
    }

    # Do not silently overwrite a previously
    # locked configuration.

    if CONFIG_PATH.exists():

        existing = load_json(
            CONFIG_PATH
        )

        # Ignore the timestamp when checking
        # whether the configuration is unchanged.

        old_content = {

            key: value

            for key, value in existing.items()

            if key != "generated_at"
        }

        new_content = {

            key: value

            for key, value in configuration.items()

            if key != "generated_at"
        }

        if old_content != new_content:

            raise FileExistsError(

                "A different locked threshold "
                "configuration already exists. "
                "Do not overwrite it silently."
            )

        print(
            "Existing locked configuration "
            "matches current results."
        )

    else:

        with open(

            CONFIG_PATH,

            "x",

            encoding="utf-8"

        ) as file:

            json.dump(

                configuration,

                file,

                indent=4,

                allow_nan=False
            )

    metrics_path = (

        OUTPUT_DIR /
        "final_threshold_validation_metrics.csv"
    )

    pd.DataFrame(

        [

            {

                "strategy": SELECTED_STRATEGY,

                **metrics,

                **probability_metrics
            }
        ]

    ).to_csv(

        metrics_path,

        index=False
    )

    search_path = (

        OUTPUT_DIR /
        "maximum_f2_search.csv"
    )

    search_table.to_csv(

        search_path,

        index=False
    )

    configuration_hash = (
        calculate_file_hash(CONFIG_PATH)
    )

    fingerprint_path = (

        OUTPUT_DIR /
        "final_threshold_config.sha256"
    )

    fingerprint_path.write_text(

        configuration_hash + "\n",

        encoding="utf-8"
    )

    print("Configuration:", CONFIG_PATH)

    print("Validation metrics:", metrics_path)

    print("Threshold search:", search_path)

    print("Configuration fingerprint:", fingerprint_path)

    print(
        "Configuration SHA256:",
        configuration_hash
    )

    return configuration


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 FINAL THRESHOLD SELECTION"
    )

    print("=" * 60)

    experiment_metadata, model_hash = (
        validate_model()
    )

    calibration_metadata = (
        validate_calibration()
    )

    (
        validation_df,
        dataset_hash,
        manifest_hash

    ) = validate_dataset_and_manifest(

        experiment_metadata,

        calibration_metadata
    )

    (
        y_true,
        probabilities,
        prediction_metadata

    ) = validate_predictions(

        validation_df,

        model_hash
    )

    (
        selected_threshold,
        metrics,
        search_table

    ) = select_maximum_f2(

        y_true,

        probabilities
    )

    comparison_hash = (
        validate_previous_optimization(

            selected_threshold,

            metrics
        )
    )

    probability_metrics = (
        calculate_probability_metrics(

            y_true,

            probabilities
        )
    )

    display_results(

        metrics,

        probability_metrics
    )

    save_final_configuration(

        selected_threshold,

        metrics,

        probability_metrics,

        search_table,

        validation_df,

        model_hash,

        dataset_hash,

        manifest_hash,

        comparison_hash,

        prediction_metadata
    )

    print("\n" + "=" * 60)

    print(
        "FINAL THRESHOLD SELECTION COMPLETED"
    )

    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print("Selected model:", SELECTED_MODEL)

    print("Probability method:", SELECTED_METHOD)

    print("Threshold strategy:", SELECTED_STRATEGY)

    print(
        "Locked threshold:",
        repr(selected_threshold)
    )

    print(
        f"Validation F2: "
        f"{metrics['f2_score']:.8f}"
    )

    print(
        f"Validation recall: "
        f"{metrics['recall'] * 100:.2f}%"
    )

    print("Threshold configuration: LOCKED")

    print("Existing models remain unchanged.")

    print("Existing agentic system remains unchanged.")

    print("No test-set predictions performed.")

    print(
        "Ready for Phase 9.4.6 "
        "Final Test Evaluation."
    )


if __name__ == "__main__":

    main()
