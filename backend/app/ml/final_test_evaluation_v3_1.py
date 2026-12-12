
import json
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
    log_loss,
    auc,
    matthews_corrcoef
)

from app.ml.preprocessing_v3 import FEATURE_COLUMNS

from scripts.validate_patient_split_v3 import (
    load_data,
    generate_dataset_fingerprint
)


# ============================================================
# CONFIGURATION
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[2]

PROJECT_DIR = BACKEND_DIR.parent

EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"

EXPERIMENT_PATH = (
    PROJECT_DIR
    / "models"
    / "experiments"
    / "v3_1"
    / EXPERIMENT_ID
)

MODEL_PATH = (
    EXPERIMENT_PATH
    / "random_forest.joblib"
)

CONFIG_PATH = (
    EXPERIMENT_PATH
    / "final_threshold_selection"
    / "final_threshold_config.json"
)

CONFIG_HASH_PATH = (
    EXPERIMENT_PATH
    / "final_threshold_selection"
    / "final_threshold_config.sha256"
)

VALIDATION_DIR = (
    BACKEND_DIR
    / "outputs"
    / "validation"
)

MANIFEST_PATH = (
    VALIDATION_DIR
    / "v3_candidate_split_manifest.csv"
)

SPLIT_METADATA_PATH = (
    VALIDATION_DIR
    / "v3_split_metadata.json"
)

OUTPUT_DIR = (
    EXPERIMENT_PATH
    / "final_test_evaluation"
)

EXPECTED_CONFIG_SHA256 = (
    "cbbf02e9bedee6df8a38949f5bbae73083"
    "aefaf1b4582d4eb67885705e185866"
)

EXPECTED_MODEL_SHA256 = (
    "6ca317bcf32e00392b15771836b11ab757"
    "36307399a629f195f72d24362b56fb"
)

EXPECTED_TEST_STAYS = 10365

EXPECTED_TEST_PATIENTS = 8157

EXPECTED_TEST_MORTALITY = 1094

EXPECTED_TEST_SURVIVAL = 9271

EXPECTED_TOTAL_STAYS = 68320

EXPECTED_TOTAL_PATIENTS = 54375

N_CALIBRATION_BINS = 10


# ============================================================
# UTILITY FUNCTIONS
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


def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(data, path):

    with open(
        path,
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def require(condition, message):

    if not condition:

        raise ValueError(message)


def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


# ============================================================
# LOCKED CONFIGURATION VALIDATION
# ============================================================

def validate_locked_configuration():

    print("\nLOCKED CONFIGURATION VALIDATION")
    print("=" * 60)

    configuration = load_json(
        CONFIG_PATH
    )

    current_hash = calculate_file_hash(
        CONFIG_PATH
    )

    saved_hash = CONFIG_HASH_PATH.read_text(
        encoding="utf-8"
    ).strip()

    require(
        current_hash == saved_hash,
        "Configuration fingerprint mismatch."
    )

    require(
        current_hash == EXPECTED_CONFIG_SHA256,
        "Configuration differs from the approved fingerprint."
    )

    require(
        configuration["experiment_id"]
        == EXPERIMENT_ID,
        "Experiment identifier mismatch."
    )

    require(
        configuration["configuration_status"]
        == "locked",
        "Configuration is not locked."
    )

    require(
        configuration["evaluation_status"]
        ["threshold_locked"] is True,
        "Threshold is not locked."
    )

    require(
        configuration["evaluation_status"]
        ["test_set_evaluated"] is False,
        "Unexpected configuration evaluation status."
    )

    model_config = configuration["model"]

    threshold_config = configuration["threshold"]

    require(
        model_config["name"] == "random_forest",
        "Unexpected model."
    )

    require(
        model_config["filename"] == MODEL_PATH.name,
        "Unexpected model filename."
    )

    require(
        model_config["probability_method"]
        == "uncalibrated",
        "Unexpected probability method."
    )

    require(
        model_config["positive_class"] == 1,
        "Unexpected positive class."
    )

    require(
        model_config["observation_window_hours"] == 24,
        "Observation window mismatch."
    )

    require(
        model_config["feature_columns"]
        == list(FEATURE_COLUMNS),
        "Feature configuration mismatch."
    )

    require(
        threshold_config["strategy"] == "maximum_f2",
        "Unexpected threshold strategy."
    )

    require(
        threshold_config["beta"] == 2.0,
        "Unexpected F-beta configuration."
    )

    require(
        threshold_config["selection_dataset"]
        == "validation",
        "Threshold was not selected on validation data."
    )

    require(
        threshold_config["classification_rule"]
        == "probability >= threshold",
        "Unexpected classification rule."
    )

    threshold = float(
        threshold_config["value"]
    )

    require(
        np.isfinite(threshold)
        and 0 <= threshold <= 1,
        "Invalid locked threshold."
    )

    require(
        threshold == 0.10802850450870666,
        "Threshold differs from the approved value."
    )

    print("Experiment:", EXPERIMENT_ID)

    print("Configuration fingerprint: PASSED")

    print("Configuration status: LOCKED")

    print("Probability method: uncalibrated")

    print("Threshold strategy: maximum_f2")

    print("Locked threshold:", repr(threshold))

    return (
        configuration,
        threshold,
        current_hash
    )


# ============================================================
# MODEL INTEGRITY VALIDATION
# ============================================================

def validate_model(configuration):

    print("\nMODEL INTEGRITY VALIDATION")
    print("=" * 60)

    current_hash = calculate_file_hash(
        MODEL_PATH
    )

    expected_hash = configuration[
        "model"
    ]["sha256"]

    require(
        current_hash == expected_hash,
        "Model fingerprint mismatch."
    )

    require(
        current_hash == EXPECTED_MODEL_SHA256,
        "Model differs from the approved fingerprint."
    )

    # Load only the trusted locally trained artifact.

    model = joblib.load(
        MODEL_PATH
    )

    require(
        hasattr(model, "predict_proba"),
        "Model does not support probability prediction."
    )

    classes = list(
        model.classes_
    )

    require(
        set(classes) == {0, 1},
        "Unexpected model classes."
    )

    if hasattr(model, "feature_names_in_"):

        require(
            list(model.feature_names_in_)
            == list(FEATURE_COLUMNS),
            "Model feature names mismatch."
        )

    positive_index = classes.index(1)

    print("Model: Random Forest")

    print("Model fingerprint: PASSED")

    print("Model SHA256:", current_hash)

    print("Classifier classes:", classes)

    print("Positive class index:", positive_index)

    return (
        model,
        positive_index,
        current_hash
    )


# ============================================================
# DATASET AND MANIFEST VALIDATION
# ============================================================

def prepare_test_dataset(configuration):

    print("\nDATASET INTEGRITY VALIDATION")
    print("=" * 60)

    df = load_data()

    split_metadata = load_json(
        SPLIT_METADATA_PATH
    )

    required_columns = {

        "subject_id",

        "stay_id",

        "mortality_target",

        *FEATURE_COLUMNS
    }

    require(
        required_columns.issubset(df.columns),
        "Required dataset columns are missing."
    )

    require(
        len(df) == EXPECTED_TOTAL_STAYS,
        "Unexpected total ICU stay count."
    )

    require(
        df["subject_id"].nunique()
        == EXPECTED_TOTAL_PATIENTS,
        "Unexpected total patient count."
    )

    require(
        not df[
            [
                "subject_id",
                "stay_id",
                "mortality_target"
            ]
        ].isna().any().any(),
        "Missing identifiers or mortality targets."
    )

    require(
        not df["stay_id"].duplicated().any(),
        "Duplicate ICU stay identifiers."
    )

    require(
        df["mortality_target"].isin([0, 1]).all(),
        "Invalid mortality targets."
    )

    dataset_hash = generate_dataset_fingerprint(
        df
    )

    require(
        dataset_hash
        == configuration["dataset"]["sha256"],
        "Dataset fingerprint differs from locked configuration."
    )

    require(
        dataset_hash
        == split_metadata["dataset_sha256"],
        "Dataset fingerprint differs from split metadata."
    )

    print("Dataset fingerprint: PASSED")

    print("Dataset SHA256:", dataset_hash)

    print("\nSPLIT MANIFEST VALIDATION")
    print("=" * 60)

    manifest_hash = calculate_file_hash(
        MANIFEST_PATH
    )

    require(
        manifest_hash
        == configuration["dataset"]["split_manifest_sha256"],
        "Manifest differs from locked configuration."
    )

    require(
        manifest_hash
        == split_metadata["manifest_sha256"],
        "Manifest fingerprint mismatch."
    )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    require(
        {
            "subject_id",
            "stay_id",
            "split"
        }.issubset(manifest.columns),
        "Required manifest columns are missing."
    )

    require(
        not manifest[
            [
                "subject_id",
                "stay_id",
                "split"
            ]
        ].isna().any().any(),
        "Missing manifest identifiers."
    )

    require(
        not manifest["stay_id"].duplicated().any(),
        "Duplicate stays in manifest."
    )

    require(
        set(manifest["split"].unique())
        == {"training", "validation", "testing"},
        "Unexpected split labels."
    )

    require(
        len(manifest) == len(df),
        "Manifest coverage mismatch."
    )

    print("Manifest fingerprint: PASSED")

    merged = df.merge(

        manifest[
            [
                "subject_id",
                "stay_id",
                "split"
            ]
        ],

        on=[
            "subject_id",
            "stay_id"
        ],

        how="outer",

        validate="one_to_one",

        indicator=True
    )

    require(
        merged["_merge"].eq("both").all(),
        "Dataset and manifest records do not match."
    )

    require(
        len(merged) == len(df),
        "Dataset coverage mismatch."
    )

    print("Dataset coverage: PASSED")

    print("\nPATIENT SEPARATION VALIDATION")
    print("=" * 60)

    train_patients = set(

        merged.loc[
            merged["split"] == "training",
            "subject_id"
        ]
    )

    validation_patients = set(

        merged.loc[
            merged["split"] == "validation",
            "subject_id"
        ]
    )

    test_patients = set(

        merged.loc[
            merged["split"] == "testing",
            "subject_id"
        ]
    )

    overlaps = {

        "train_validation": len(
            train_patients & validation_patients
        ),

        "train_test": len(
            train_patients & test_patients
        ),

        "validation_test": len(
            validation_patients & test_patients
        )
    }

    for name, count in overlaps.items():

        print(f"{name}: {count}")

        require(
            count == 0,
            f"Patient overlap detected: {name}"
        )

    print("Patient separation: PASSED")

    # Training prevalence is used for the
    # constant-probability baseline.

    training_df = merged.loc[
        merged["split"] == "training"
    ]

    training_prevalence = float(

        training_df[
            "mortality_target"
        ].mean()
    )

    require(
        0 < training_prevalence < 1,
        "Invalid training mortality prevalence."
    )

    # Extract only the reserved test records
    # for model inference.

    test_df = merged.loc[

        merged["split"] == "testing"

    ].copy()

    test_df = test_df.sort_values(

        [
            "subject_id",
            "stay_id"
        ]

    ).reset_index(drop=True)

    test_stays = len(test_df)

    test_patient_count = int(
        test_df["subject_id"].nunique()
    )

    mortality_cases = int(
        test_df["mortality_target"].sum()
    )

    survival_cases = (
        test_stays - mortality_cases
    )

    require(
        test_stays == EXPECTED_TEST_STAYS,
        "Unexpected test stay count."
    )

    require(
        test_patient_count == EXPECTED_TEST_PATIENTS,
        "Unexpected test patient count."
    )

    require(
        mortality_cases == EXPECTED_TEST_MORTALITY,
        "Unexpected test mortality count."
    )

    require(
        survival_cases == EXPECTED_TEST_SURVIVAL,
        "Unexpected test survival count."
    )

    print("\nRESERVED TEST DATASET")
    print("=" * 60)

    print(f"ICU stays: {test_stays:,}")

    print(f"Unique patients: {test_patient_count:,}")

    print(f"Mortality cases: {mortality_cases:,}")

    print(f"Survival cases: {survival_cases:,}")

    print(
        f"Mortality prevalence: "
        f"{mortality_cases / test_stays:.6f}"
    )

    print(
        f"Training prevalence baseline: "
        f"{training_prevalence:.6f}"
    )

    return (

        test_df,

        training_prevalence,

        dataset_hash,

        manifest_hash,

        overlaps
    )


# ============================================================
# TEST PROBABILITY PREDICTION
# ============================================================

def generate_test_predictions(
    model,
    positive_index,
    test_df,
    threshold
):

    print("\nFROZEN MODEL TEST PREDICTION")
    print("=" * 60)

    X_test = test_df[
        list(FEATURE_COLUMNS)
    ].copy()

    for column in FEATURE_COLUMNS:

        X_test[column] = pd.to_numeric(

            X_test[column],

            errors="coerce"
        )

    require(
        not np.isinf(
            X_test.to_numpy(dtype=float)
        ).any(),
        "Infinite test feature values detected."
    )

    y_test = test_df[
        "mortality_target"
    ].astype(int).to_numpy()

    # No fitting or recalibration occurs here.

    probabilities = model.predict_proba(

        X_test

    )[:, positive_index]

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    require(
        probabilities.shape == y_test.shape,
        "Prediction shape mismatch."
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities detected."
    )

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        "Probabilities outside [0, 1]."
    )

    predictions = (

        probabilities >= threshold

    ).astype(int)

    print("Probability validation: PASSED")

    print(f"Test predictions: {len(predictions):,}")

    print("Applied threshold:", repr(threshold))

    print(
        f"Positive classifications: "
        f"{predictions.sum():,}"
    )

    print(
        f"Negative classifications: "
        f"{(predictions == 0).sum():,}"
    )

    return (
        y_test,
        probabilities,
        predictions
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def calculate_classification_metrics(
    y_true,
    predictions
):

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]

    ).ravel()

    specificity = safe_divide(
        tn,
        tn + fp
    )

    npv = safe_divide(
        tn,
        tn + fn
    )

    metrics = {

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

        "specificity": specificity,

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

        "negative_predictive_value": npv,

        "matthews_correlation_coefficient": float(
            matthews_corrcoef(
                y_true,
                predictions
            )
        ),

        "false_positive_rate": safe_divide(
            fp,
            fp + tn
        ),

        "false_negative_rate": safe_divide(
            fn,
            fn + tp
        ),

        "alert_rate": float(
            np.mean(predictions)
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
        )
    }

    return metrics


# ============================================================
# PROBABILITY AND DISCRIMINATION METRICS
# ============================================================

def calculate_probability_metrics(
    y_true,
    probabilities
):

    precision, recall, _ = precision_recall_curve(

        y_true,

        probabilities
    )

    prevalence = float(
        np.mean(y_true)
    )

    mean_probability = float(
        np.mean(probabilities)
    )

    average_precision = float(

        average_precision_score(

            y_true,

            probabilities
        )
    )

    metrics = {

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "average_precision": average_precision,

        "trapezoidal_pr_auc": float(
            auc(
                recall,
                precision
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

        "mortality_prevalence": prevalence,

        "mean_predicted_probability":
            mean_probability,

        "calibration_bias":
            mean_probability - prevalence,

        "ap_lift_over_prevalence": safe_divide(
            average_precision,
            prevalence
        )
    }

    return metrics


# ============================================================
# CALIBRATION ANALYSIS
# ============================================================

def create_calibration_table(
    y_true,
    probabilities,
    strategy="uniform",
    n_bins=N_CALIBRATION_BINS
):

    if strategy == "uniform":

        edges = np.linspace(
            0,
            1,
            n_bins + 1
        )

    elif strategy == "quantile":

        edges = np.quantile(

            probabilities,

            np.linspace(
                0,
                1,
                n_bins + 1
            )
        )

        edges[0] = 0.0

        edges[-1] = 1.0

        edges = np.unique(edges)

    else:

        raise ValueError(
            "Unknown calibration strategy."
        )

    # Left-inclusive bins, with probability
    # 1.0 included in the final bin.

    bin_indices = np.searchsorted(

        edges[1:-1],

        probabilities,

        side="right"
    )

    rows = []

    total_stays = len(y_true)

    for index in range(
        len(edges) - 1
    ):

        mask = (
            bin_indices == index
        )

        count = int(
            mask.sum()
        )

        if count == 0:

            continue

        mean_predicted = float(
            probabilities[mask].mean()
        )

        observed_rate = float(
            y_true[mask].mean()
        )

        gap = (
            mean_predicted - observed_rate
        )

        weight = (
            count / total_stays
        )

        rows.append({

            "bin": index + 1,

            "lower_bound": float(
                edges[index]
            ),

            "upper_bound": float(
                edges[index + 1]
            ),

            "patient_stays": count,

            "mortality_cases": int(
                y_true[mask].sum()
            ),

            "mean_predicted_probability":
                mean_predicted,

            "observed_mortality_rate":
                observed_rate,

            "calibration_gap": gap,

            "absolute_calibration_error":
                abs(gap),

            "bin_weight": weight,

            "weighted_calibration_error":
                weight * abs(gap)
        })

    table = pd.DataFrame(rows)

    require(
        int(table["patient_stays"].sum())
        == total_stays,
        "Calibration bin coverage mismatch."
    )

    require(
        int(table["mortality_cases"].sum())
        == int(y_true.sum()),
        "Calibration mortality count mismatch."
    )

    ece = float(

        table[
            "weighted_calibration_error"
        ].sum()
    )

    mce = float(

        table[
            "absolute_calibration_error"
        ].max()
    )

    return table, ece, mce


def evaluate_calibration(
    y_true,
    probabilities
):

    print("\nTEST CALIBRATION ANALYSIS")
    print("=" * 60)

    uniform_table, uniform_ece, uniform_mce = (

        create_calibration_table(

            y_true,

            probabilities,

            strategy="uniform"
        )
    )

    quantile_table, quantile_ece, quantile_mce = (

        create_calibration_table(

            y_true,

            probabilities,

            strategy="quantile"
        )
    )

    calibration_metrics = {

        "uniform_ece": uniform_ece,

        "uniform_mce": uniform_mce,

        "quantile_ece": quantile_ece,

        "quantile_mce": quantile_mce,

        "observed_mortality_rate": float(
            y_true.mean()
        ),

        "mean_predicted_probability": float(
            probabilities.mean()
        ),

        "calibration_bias": float(
            probabilities.mean()
            - y_true.mean()
        )
    }

    for name, value in calibration_metrics.items():

        print(
            f"{name:<32}{value:.8f}"
        )

    print("\nUNIFORM CALIBRATION TABLE")
    print("=" * 60)

    print(
        uniform_table.round(4).to_string(
            index=False
        )
    )

    print("\nQUANTILE CALIBRATION TABLE")
    print("=" * 60)

    print(
        quantile_table.round(4).to_string(
            index=False
        )
    )

    return (

        uniform_table,

        quantile_table,

        calibration_metrics
    )


# ============================================================
# BASELINE COMPARISON
# ============================================================

def evaluate_baselines(
    y_true,
    probabilities,
    predictions,
    training_prevalence
):

    print("\nBASELINE COMPARISON")
    print("=" * 60)

    # Classification baseline:
    # Predict survival for every test stay.

    all_survival_predictions = np.zeros(

        len(y_true),

        dtype=int
    )

    # Probability baseline:
    # Predict the training mortality prevalence
    # for every test stay.

    constant_probabilities = np.full(

        len(y_true),

        training_prevalence,

        dtype=float
    )

    model_classification = (

        calculate_classification_metrics(

            y_true,

            predictions
        )
    )

    survival_classification = (

        calculate_classification_metrics(

            y_true,

            all_survival_predictions
        )
    )

    classification_comparison = pd.DataFrame([

        {

            "method": "all_survival_baseline",

            **survival_classification
        },

        {

            "method": "v3_1_random_forest",

            **model_classification
        }
    ])

    baseline_probability_metrics = (

        calculate_probability_metrics(

            y_true,

            constant_probabilities
        )
    )

    model_probability_metrics = (

        calculate_probability_metrics(

            y_true,

            probabilities
        )
    )

    probability_comparison = pd.DataFrame([

        {

            "method":
                "training_prevalence_baseline",

            **baseline_probability_metrics
        },

        {

            "method":
                "v3_1_random_forest",

            **model_probability_metrics
        }
    ])

    baseline_brier = (

        baseline_probability_metrics[
            "brier_score"
        ]
    )

    model_brier = (

        model_probability_metrics[
            "brier_score"
        ]
    )

    brier_skill_score = (

        1 - model_brier / baseline_brier
    )

    print("\nCLASSIFICATION BASELINES")

    print(

        classification_comparison[

            [

                "method",

                "accuracy",

                "precision",

                "recall",

                "specificity",

                "f1_score",

                "f2_score",

                "balanced_accuracy"
            ]

        ].round(4).to_string(index=False)
    )

    print("\nPROBABILITY BASELINES")

    print(

        probability_comparison[

            [

                "method",

                "roc_auc",

                "average_precision",

                "brier_score",

                "log_loss"
            ]

        ].round(6).to_string(index=False)
    )

    print(
        f"\nBrier skill score: "
        f"{brier_skill_score:.8f}"
    )

    return (

        classification_comparison,

        probability_comparison,

        float(brier_skill_score)
    )


# ============================================================
# VALIDATION VS TEST COMPARISON
# ============================================================

def compare_validation_and_test(

    configuration,

    classification_metrics,

    probability_metrics
):

    print("\nVALIDATION VS TEST COMPARISON")
    print("=" * 60)

    validation_metrics = {

        **configuration[
            "validation_classification_metrics"
        ],

        **configuration[
            "validation_probability_metrics"
        ]
    }

    test_metrics = {

        **classification_metrics,

        **probability_metrics
    }

    selected_metrics = [

        "accuracy",

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy",

        "negative_predictive_value",

        "alert_rate",

        "roc_auc",

        "average_precision",

        "brier_score",

        "log_loss"
    ]

    rows = []

    for metric in selected_metrics:

        validation_value = float(
            validation_metrics[metric]
        )

        test_value = float(
            test_metrics[metric]
        )

        rows.append({

            "metric": metric,

            "validation": validation_value,

            "test": test_value,

            "difference":
                test_value - validation_value
        })

    comparison = pd.DataFrame(rows)

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    return comparison


# ============================================================
# VISUALISATION UTILITIES
# ============================================================

def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(

        path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("Plot saved:", path)

    return path


# ============================================================
# PLOT 1: CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    y_true,
    predictions
):

    matrix = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(

        matrix,

        cmap="Blues"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    labels = [

        ["TN", "FP"],

        ["FN", "TP"]
    ]

    for row in range(2):

        for column in range(2):

            value = matrix[row, column]

            text_color = (

                "white"

                if value > matrix.max() / 2

                else "black"
            )

            ax.text(

                column,

                row,

                f"{labels[row][column]}\n{value:,}",

                ha="center",

                va="center",

                fontsize=16,

                color=text_color
            )

    ax.set_xticks(
        [0, 1],
        ["Survival", "Mortality"]
    )

    ax.set_yticks(
        [0, 1],
        ["Survival", "Mortality"]
    )

    ax.set_xlabel("Predicted outcome")

    ax.set_ylabel("Actual outcome")

    ax.set_title(
        "V3.1 Random Forest\n"
        "Final Test Confusion Matrix"
    )

    return save_figure(

        fig,

        "test_confusion_matrix.png"
    )


# ============================================================
# PLOT 2: ROC CURVE
# ============================================================

def plot_roc_curve(
    y_true,
    probabilities,
    classification_metrics
):

    fpr, tpr, _ = roc_curve(

        y_true,

        probabilities
    )

    roc_auc = roc_auc_score(

        y_true,

        probabilities
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(

        fpr,

        tpr,

        linewidth=2,

        label=f"Random Forest (AUC = {roc_auc:.4f})"
    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        label="Random ranking (AUC = 0.5000)"
    )

    ax.scatter(

        classification_metrics[
            "false_positive_rate"
        ],

        classification_metrics["recall"],

        color="red",

        s=65,

        zorder=5,

        label="Locked Maximum F2 operating point"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.set_xlabel("False positive rate")

    ax.set_ylabel("True positive rate")

    ax.set_title(
        "V3.1 Random Forest\n"
        "Final Test ROC Curve"
    )

    ax.grid(alpha=0.2)

    ax.legend(loc="lower right")

    return save_figure(

        fig,

        "test_roc_curve.png"
    )


# ============================================================
# PLOT 3: PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall_curve(
    y_true,
    probabilities,
    classification_metrics
):

    precision, recall, _ = precision_recall_curve(

        y_true,

        probabilities
    )

    average_precision = average_precision_score(

        y_true,

        probabilities
    )

    prevalence = float(
        y_true.mean()
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.step(

        recall,

        precision,

        where="post",

        linewidth=2,

        label=(
            f"Random Forest "
            f"(AP = {average_precision:.4f})"
        )
    )

    ax.axhline(

        prevalence,

        linestyle="--",

        label=(
            f"Prevalence baseline "
            f"({prevalence:.4f})"
        )
    )

    ax.scatter(

        classification_metrics["recall"],

        classification_metrics["precision"],

        color="red",

        s=65,

        zorder=5,

        label="Locked Maximum F2 operating point"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "V3.1 Random Forest\n"
        "Final Test Precision-Recall Curve"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    return save_figure(

        fig,

        "test_precision_recall_curve.png"
    )


# ============================================================
# PLOTS 4 AND 5: CALIBRATION CURVES
# ============================================================

def plot_calibration_curve(
    table,
    strategy,
    ece
):

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        label="Perfect calibration"
    )

    ax.plot(

        table[
            "mean_predicted_probability"
        ],

        table[
            "observed_mortality_rate"
        ],

        marker="o",

        linewidth=2,

        label=f"Random Forest (ECE = {ece:.4f})"
    )

    for _, row in table.iterrows():

        ax.annotate(

            f"n={int(row['patient_stays']):,}",

            (

                row[
                    "mean_predicted_probability"
                ],

                row[
                    "observed_mortality_rate"
                ]
            ),

            xytext=(5, 6),

            textcoords="offset points",

            fontsize=7
        )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.set_xlabel(
        "Mean predicted mortality probability"
    )

    ax.set_ylabel(
        "Observed mortality rate"
    )

    ax.set_title(

        "V3.1 Random Forest\n"

        f"Final Test Calibration — "
        f"{strategy.capitalize()}"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    return save_figure(

        fig,

        f"test_calibration_{strategy}.png"
    )


# ============================================================
# PLOT 6: PROBABILITY DISTRIBUTION
# ============================================================

def plot_probability_distribution(
    y_true,
    probabilities,
    threshold
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bins = np.linspace(
        0,
        1,
        41
    )

    ax.hist(

        probabilities[y_true == 0],

        bins=bins,

        density=True,

        alpha=0.6,

        label="Survival"
    )

    ax.hist(

        probabilities[y_true == 1],

        bins=bins,

        density=True,

        alpha=0.6,

        label="Mortality"
    )

    ax.axvline(

        threshold,

        color="red",

        linestyle="--",

        linewidth=2,

        label=f"Locked threshold = {threshold:.4f}"
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel(
        "Predicted mortality probability"
    )

    ax.set_ylabel("Probability density")

    ax.set_title(
        "V3.1 Random Forest\n"
        "Final Test Probability Distribution"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    return save_figure(

        fig,

        "test_probability_distribution.png"
    )


# ============================================================
# PLOT 7: VALIDATION VS TEST PERFORMANCE
# ============================================================

def plot_validation_test_comparison(
    comparison
):

    metrics = [

        "roc_auc",

        "average_precision",

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy"
    ]

    table = comparison.set_index(

        "metric"

    ).loc[metrics]

    x = np.arange(
        len(metrics)
    )

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    validation_bars = ax.bar(

        x - width / 2,

        table["validation"],

        width,

        label="Validation"
    )

    test_bars = ax.bar(

        x + width / 2,

        table["test"],

        width,

        label="Test"
    )

    ax.bar_label(

        validation_bars,

        fmt="%.3f",

        fontsize=8,

        padding=3
    )

    ax.bar_label(

        test_bars,

        fmt="%.3f",

        fontsize=8,

        padding=3
    )

    ax.set_xticks(

        x,

        [

            "ROC-AUC",

            "AP",

            "Precision",

            "Recall",

            "Specificity",

            "F1",

            "F2",

            "Balanced\nAccuracy"
        ]
    )

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("Performance score")

    ax.set_title(
        "V3.1 Random Forest\n"
        "Validation vs Final Test Performance"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    return save_figure(

        fig,

        "validation_vs_test_performance.png"
    )


# ============================================================
# GENERATE ALL VISUALISATIONS
# ============================================================

def generate_visualisations(

    y_true,

    probabilities,

    predictions,

    threshold,

    classification_metrics,

    uniform_table,

    quantile_table,

    calibration_metrics,

    comparison
):

    print("\nGENERATING EVALUATION GRAPHS")
    print("=" * 60)

    paths = [

        plot_confusion_matrix(

            y_true,

            predictions
        ),

        plot_roc_curve(

            y_true,

            probabilities,

            classification_metrics
        ),

        plot_precision_recall_curve(

            y_true,

            probabilities,

            classification_metrics
        ),

        plot_calibration_curve(

            uniform_table,

            "uniform",

            calibration_metrics["uniform_ece"]
        ),

        plot_calibration_curve(

            quantile_table,

            "quantile",

            calibration_metrics["quantile_ece"]
        ),

        plot_probability_distribution(

            y_true,

            probabilities,

            threshold
        ),

        plot_validation_test_comparison(

            comparison
        )
    ]

    return paths


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_final_results(

    classification_metrics,

    probability_metrics
):

    print("\nFINAL TEST CLASSIFICATION METRICS")
    print("=" * 60)

    for name, value in classification_metrics.items():

        if isinstance(value, int):

            print(
                f"{name:<35}{value:,}"
            )

        else:

            print(
                f"{name:<35}{value:.8f}"
            )

    print("\nFINAL TEST CONFUSION MATRIX")
    print("=" * 60)

    matrix = pd.DataFrame(

        [

            [

                classification_metrics[
                    "true_negatives"
                ],

                classification_metrics[
                    "false_positives"
                ]
            ],

            [

                classification_metrics[
                    "false_negatives"
                ],

                classification_metrics[
                    "true_positives"
                ]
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

    print(
        matrix.to_string()
    )

    print("\nFINAL TEST PROBABILITY METRICS")
    print("=" * 60)

    for name, value in probability_metrics.items():

        print(
            f"{name:<35}{value:.8f}"
        )


# ============================================================
# SAVE EVALUATION RESULTS
# ============================================================

def save_evaluation_results(

    configuration,

    configuration_hash,

    model_hash,

    dataset_hash,

    manifest_hash,

    overlaps,

    threshold,

    test_df,

    y_true,

    probabilities,

    predictions,

    classification_metrics,

    probability_metrics,

    calibration_metrics,

    uniform_table,

    quantile_table,

    classification_baselines,

    probability_baselines,

    training_prevalence,

    brier_skill_score,

    comparison,

    plot_paths
):

    print("\nSAVING FINAL TEST RESULTS")
    print("=" * 60)

    tables = {

        "test_classification_metrics.csv":

            pd.DataFrame([
                classification_metrics
            ]),

        "test_probability_metrics.csv":

            pd.DataFrame([
                probability_metrics
            ]),

        "test_calibration_metrics.csv":

            pd.DataFrame([
                calibration_metrics
            ]),

        "test_calibration_uniform.csv":

            uniform_table,

        "test_calibration_quantile.csv":

            quantile_table,

        "classification_baseline_comparison.csv":

            classification_baselines,

        "probability_baseline_comparison.csv":

            probability_baselines,

        "validation_vs_test_comparison.csv":

            comparison
    }

    artifact_paths = list(plot_paths)

    for filename, table in tables.items():

        path = OUTPUT_DIR / filename

        table.to_csv(

            path,

            index=False,

            float_format="%.17g"
        )

        artifact_paths.append(path)

        print("Saved:", path)

    # Save patient-level predictions locally
    # for Phase 9.4.7 patient-clustered bootstrap.
    #
    # This file contains restricted research data.
    # Never upload it to a public repository.

    predictions_path = (

        OUTPUT_DIR

        / "test_predictions.npz"
    )

    np.savez_compressed(

        predictions_path,

        subject_id=test_df[
            "subject_id"
        ].to_numpy(dtype=np.int64),

        stay_id=test_df[
            "stay_id"
        ].to_numpy(dtype=np.int64),

        y_true=np.asarray(
            y_true,
            dtype=np.int8
        ),

        probabilities=np.asarray(
            probabilities,
            dtype=np.float64
        ),

        predictions=np.asarray(
            predictions,
            dtype=np.int8
        ),

        threshold=np.asarray(
            threshold,
            dtype=np.float64
        )
    )

    artifact_paths.append(
        predictions_path
    )

    print(
        "Restricted predictions:",
        predictions_path
    )

    # Verify that the source artifacts
    # were not modified during evaluation.

    require(

        calculate_file_hash(CONFIG_PATH)
        == configuration_hash,

        "Locked configuration changed during evaluation."
    )

    require(

        calculate_file_hash(MODEL_PATH)
        == model_hash,

        "Model changed during evaluation."
    )

    require(

        calculate_file_hash(MANIFEST_PATH)
        == manifest_hash,

        "Manifest changed during evaluation."
    )

    artifact_hashes = {

        path.name: calculate_file_hash(path)

        for path in artifact_paths
    }

    metadata = {

        "evaluation_version": "1.0",

        "experiment_version": "v3_1",

        "experiment_id": EXPERIMENT_ID,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "evaluation_status": "completed",

        "evaluation_type":
            "retrospective_internal_test_evaluation",

        "research_only": True,

        "clinical_validation_completed": False,

        "model": {

            "name": "random_forest",

            "filename": MODEL_PATH.name,

            "sha256": model_hash,

            "probability_method":
                "uncalibrated",

            "positive_class": 1,

            "observation_window_hours": 24,

            "prediction_target":
                "In-hospital mortality",

            "feature_columns":
                list(FEATURE_COLUMNS)
        },

        "locked_configuration": {

            "filename": CONFIG_PATH.name,

            "sha256": configuration_hash,

            "threshold": threshold,

            "threshold_strategy":
                "maximum_f2",

            "classification_rule":
                "probability >= threshold",

            "threshold_selection_dataset":
                "validation"
        },

        "dataset": {

            "name":
                "ml.mortality_features_v3_clean",

            "sha256": dataset_hash,

            "split_manifest_sha256":
                manifest_hash,

            "group_column": "subject_id",

            "evaluation_split": "testing",

            "test_stays": int(
                len(test_df)
            ),

            "test_unique_patients": int(
                test_df["subject_id"].nunique()
            ),

            "test_mortality_cases": int(
                y_true.sum()
            ),

            "test_survival_cases": int(
                (y_true == 0).sum()
            ),

            "test_mortality_prevalence": float(
                y_true.mean()
            ),

            "patient_overlap": overlaps
        },

        "classification_metrics":
            classification_metrics,

        "probability_metrics":
            probability_metrics,

        "calibration_metrics":
            calibration_metrics,

        "calibration_configuration": {

            "requested_bins":
                N_CALIBRATION_BINS,

            "uniform_nonempty_bins":
                len(uniform_table),

            "quantile_nonempty_bins":
                len(quantile_table),

            "bin_rule":
                "Left-inclusive; final bin includes 1.0"
        },

        "baseline_comparison": {

            "classification_baseline":
                "all_survival",

            "probability_baseline":
                "training_mortality_prevalence",

            "training_mortality_prevalence":
                training_prevalence,

            "brier_skill_score":
                brier_skill_score
        },

        "validation_metrics": {

            **configuration[
                "validation_classification_metrics"
            ],

            **configuration[
                "validation_probability_metrics"
            ]
        },

        "validation_checks": {

            "configuration_fingerprint_passed":
                True,

            "model_fingerprint_passed":
                True,

            "dataset_fingerprint_passed":
                True,

            "manifest_fingerprint_passed":
                True,

            "patient_separation_passed":
                True,

            "dataset_coverage_passed":
                True,

            "probability_validation_passed":
                True,

            "source_artifact_integrity_passed":
                True
        },

        "evaluation_constraints": {

            "model_retrained": False,

            "threshold_changed": False,

            "probability_recalibrated": False,

            "test_set_evaluated": True,

            "existing_agentic_system_modified":
                False
        },

        "environment": {

            "python_version":
                platform.python_version(),

            "numpy_version":
                np.__version__,

            "pandas_version":
                pd.__version__,

            "scikit_learn_version":
                sklearn.__version__,

            "joblib_version":
                joblib.__version__,

            "matplotlib_version":
                matplotlib.__version__
        },

        "source_code_sha256":
            calculate_file_hash(
                Path(__file__)
            ),

        "artifact_sha256":
            artifact_hashes,

        "test_predictions_sha256":
            artifact_hashes[
                predictions_path.name
            ],

        "limitations": [

            "Retrospective internal evaluation "
            "using MIMIC-IV.",

            "The original V3 test split was "
            "previously examined.",

            "The V3.1 test split is not a "
            "completely independent external "
            "validation dataset.",

            "Point estimates do not quantify "
            "statistical uncertainty.",

            "Multiple ICU stays may belong "
            "to the same patient.",

            "Patient-clustered bootstrap "
            "confidence intervals remain pending.",

            "Calibration errors depend on "
            "the selected binning strategy.",

            "Zero-denominator classification "
            "metrics use a zero convention.",

            "Maximum F2 does not establish "
            "clinical utility or safety.",

            "External and prospective validation "
            "remain necessary."
        ]
    }

    metadata_path = (

        OUTPUT_DIR

        / "final_test_evaluation_metadata.json"
    )

    save_json(

        metadata,

        metadata_path
    )

    metadata_hash = calculate_file_hash(
        metadata_path
    )

    metadata_hash_path = (

        OUTPUT_DIR

        / "final_test_evaluation_metadata.sha256"
    )

    metadata_hash_path.write_text(

        metadata_hash + "\n",

        encoding="utf-8"
    )

    print("Metadata:", metadata_path)

    print(
        "Metadata fingerprint:",
        metadata_hash_path
    )

    print(
        "Metadata SHA256:",
        metadata_hash
    )

    return metadata


# ============================================================
# MAIN EVALUATION WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 FINAL TEST EVALUATION"
    )

    print("=" * 60)

    # Prevent accidental replacement of a
    # previous completed or partial evaluation.

    if OUTPUT_DIR.exists():

        raise FileExistsError(

            f"Evaluation directory already exists: "
            f"{OUTPUT_DIR}\n"

            "Inspect and preserve the previous "
            "evaluation before attempting another run."
        )

    (

        configuration,

        threshold,

        configuration_hash

    ) = validate_locked_configuration()

    (

        model,

        positive_index,

        model_hash

    ) = validate_model(
        configuration
    )

    (

        test_df,

        training_prevalence,

        dataset_hash,

        manifest_hash,

        overlaps

    ) = prepare_test_dataset(
        configuration
    )

    # Create the evaluation directory before
    # performing reserved test inference.

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=False
    )

    (

        y_true,

        probabilities,

        predictions

    ) = generate_test_predictions(

        model,

        positive_index,

        test_df,

        threshold
    )

    classification_metrics = (

        calculate_classification_metrics(

            y_true,

            predictions
        )
    )

    probability_metrics = (

        calculate_probability_metrics(

            y_true,

            probabilities
        )
    )

    display_final_results(

        classification_metrics,

        probability_metrics
    )

    (

        uniform_table,

        quantile_table,

        calibration_metrics

    ) = evaluate_calibration(

        y_true,

        probabilities
    )

    (

        classification_baselines,

        probability_baselines,

        brier_skill_score

    ) = evaluate_baselines(

        y_true,

        probabilities,

        predictions,

        training_prevalence
    )

    comparison = compare_validation_and_test(

        configuration,

        classification_metrics,

        probability_metrics
    )

    plot_paths = generate_visualisations(

        y_true,

        probabilities,

        predictions,

        threshold,

        classification_metrics,

        uniform_table,

        quantile_table,

        calibration_metrics,

        comparison
    )

    save_evaluation_results(

        configuration,

        configuration_hash,

        model_hash,

        dataset_hash,

        manifest_hash,

        overlaps,

        threshold,

        test_df,

        y_true,

        probabilities,

        predictions,

        classification_metrics,

        probability_metrics,

        calibration_metrics,

        uniform_table,

        quantile_table,

        classification_baselines,

        probability_baselines,

        training_prevalence,

        brier_skill_score,

        comparison,

        plot_paths
    )

    print("\n" + "=" * 60)

    print(
        "FINAL TEST EVALUATION COMPLETED"
    )

    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print("Model: Random Forest")

    print("Probability method: uncalibrated")

    print("Locked threshold:", repr(threshold))

    print(
        f"Test ROC-AUC: "
        f"{probability_metrics['roc_auc']:.6f}"
    )

    print(
        f"Test average precision: "
        f"{probability_metrics['average_precision']:.6f}"
    )

    print(
        f"Test recall: "
        f"{classification_metrics['recall']:.6f}"
    )

    print(
        f"Test precision: "
        f"{classification_metrics['precision']:.6f}"
    )

    print(
        f"Test F2 score: "
        f"{classification_metrics['f2_score']:.6f}"
    )

    print(
        f"Test Brier score: "
        f"{probability_metrics['brier_score']:.6f}"
    )

    print("Model retrained: NO")

    print("Threshold changed: NO")

    print("Probability recalibrated: NO")

    print("Existing agentic system modified: NO")

    print("Test dataset evaluated: YES")

    print("Results directory:", OUTPUT_DIR)

    print(
        "Ready for Phase 9.4.7 "
        "Patient-Clustered Bootstrap "
        "Confidence Intervals."
    )


if __name__ == "__main__":
    main()
