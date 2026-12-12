
import json
import hashlib
import platform
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from app.ml.final_test_evaluation_v3_1 import (
    calculate_classification_metrics,
    calculate_probability_metrics,
    create_calibration_table
)


# ============================================================
# EXPERIMENT CONFIGURATION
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

TEST_EVALUATION_DIR = (
    EXPERIMENT_PATH
    / "final_test_evaluation"
)

OUTPUT_DIR = (
    EXPERIMENT_PATH
    / "bootstrap_evaluation"
)

METADATA_PATH = (
    TEST_EVALUATION_DIR
    / "final_test_evaluation_metadata.json"
)

METADATA_HASH_PATH = (
    TEST_EVALUATION_DIR
    / "final_test_evaluation_metadata.sha256"
)

PREDICTIONS_PATH = (
    TEST_EVALUATION_DIR
    / "test_predictions.npz"
)

CONFIG_PATH = (
    EXPERIMENT_PATH
    / "final_threshold_selection"
    / "final_threshold_config.json"
)

EXPECTED_CONFIG_SHA256 = (
    "cbbf02e9bedee6df8a38949f5bbae73083"
    "aefaf1b4582d4eb67885705e185866"
)

EXPECTED_MODEL_SHA256 = (
    "6ca317bcf32e00392b15771836b11ab757"
    "36307399a629f195f72d24362b56fb"
)

EXPECTED_THRESHOLD = 0.10802850450870666

EXPECTED_STAYS = 10365

EXPECTED_PATIENTS = 8157

EXPECTED_MORTALITY = 1094

EXPECTED_SURVIVAL = 9271

N_BOOTSTRAP = 2000

CONFIDENCE_LEVEL = 0.95

RANDOM_STATE = 42

N_CALIBRATION_BINS = 10

METRIC_COLUMNS = [

    "accuracy",

    "precision",

    "recall",

    "specificity",

    "f1_score",

    "f2_score",

    "balanced_accuracy",

    "negative_predictive_value",

    "matthews_correlation_coefficient",

    "false_positive_rate",

    "false_negative_rate",

    "alert_rate",

    "roc_auc",

    "average_precision",

    "trapezoidal_pr_auc",

    "brier_score",

    "log_loss",

    "mortality_prevalence",

    "mean_predicted_probability",

    "calibration_bias",

    "ap_lift_over_prevalence",

    "uniform_ece",

    "uniform_mce",

    "quantile_ece",

    "quantile_mce",

    "brier_skill_score"
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:

        raise ValueError(message)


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


# ============================================================
# VERIFY FINAL TEST EVALUATION
# ============================================================

def validate_test_evaluation():

    print("\nFINAL TEST EVALUATION VALIDATION")
    print("=" * 60)

    metadata = load_json(
        METADATA_PATH
    )

    expected_hash = (
        METADATA_HASH_PATH
        .read_text(encoding="utf-8")
        .strip()
    )

    actual_hash = calculate_file_hash(
        METADATA_PATH
    )

    require(
        actual_hash == expected_hash,
        "Test evaluation metadata fingerprint mismatch."
    )

    require(
        metadata["experiment_id"]
        == EXPERIMENT_ID,
        "Experiment ID mismatch."
    )

    require(
        metadata["evaluation_status"]
        == "completed",
        "Final test evaluation is not completed."
    )

    require(
        metadata["dataset"]["evaluation_split"]
        == "testing",
        "Predictions are not from the test dataset."
    )

    constraints = metadata[
        "evaluation_constraints"
    ]

    require(
        constraints["test_set_evaluated"] is True,
        "Test evaluation has not been performed."
    )

    require(
        constraints["model_retrained"] is False,
        "Unexpected model retraining."
    )

    require(
        constraints["threshold_changed"] is False,
        "Unexpected threshold modification."
    )

    require(
        constraints["probability_recalibrated"]
        is False,
        "Unexpected probability recalibration."
    )

    require(
        constraints["existing_agentic_system_modified"]
        is False,
        "Unexpected agentic system modification."
    )

    require(
        metadata["model"]["sha256"]
        == EXPECTED_MODEL_SHA256,
        "Unexpected model fingerprint in metadata."
    )

    require(
        metadata["model"]["probability_method"]
        == "uncalibrated",
        "Unexpected probability method."
    )

    print("Experiment:", EXPERIMENT_ID)

    print("Evaluation status: COMPLETED")

    print("Metadata fingerprint: PASSED")

    print("Evaluation constraints: PASSED")

    # Verify all existing evaluation artifacts.

    print("\nSOURCE ARTIFACT VALIDATION")
    print("=" * 60)

    artifact_hashes = metadata[
        "artifact_sha256"
    ]

    require(
        len(artifact_hashes) == 16,
        "Unexpected number of evaluation artifacts."
    )

    for filename, expected in artifact_hashes.items():

        path = TEST_EVALUATION_DIR / filename

        require(
            path.is_file(),
            f"Missing evaluation artifact: {filename}"
        )

        actual = calculate_file_hash(path)

        require(
            actual == expected,
            f"Artifact fingerprint mismatch: {filename}"
        )

        print(f"{filename}: PASSED")

    print(
        f"\nVerified artifacts: "
        f"{len(artifact_hashes)}"
    )

    return metadata, actual_hash


# ============================================================
# VERIFY LOCKED THRESHOLD
# ============================================================

def validate_locked_configuration(metadata):

    print("\nLOCKED CONFIGURATION VALIDATION")
    print("=" * 60)

    configuration = load_json(
        CONFIG_PATH
    )

    configuration_hash = calculate_file_hash(
        CONFIG_PATH
    )

    require(
        configuration_hash
        == EXPECTED_CONFIG_SHA256,
        "Locked configuration fingerprint mismatch."
    )

    require(
        configuration_hash
        == metadata["locked_configuration"]["sha256"],
        "Configuration differs from test evaluation."
    )

    require(
        configuration["experiment_id"]
        == EXPERIMENT_ID,
        "Configuration experiment mismatch."
    )

    require(
        configuration["configuration_status"]
        == "locked",
        "Configuration is not locked."
    )

    require(
        configuration["model"]["sha256"]
        == EXPECTED_MODEL_SHA256,
        "Configuration model fingerprint mismatch."
    )

    require(
        configuration["threshold"]["strategy"]
        == "maximum_f2",
        "Unexpected threshold strategy."
    )

    threshold = float(
        configuration["threshold"]["value"]
    )

    require(
        threshold == EXPECTED_THRESHOLD,
        "Unexpected locked threshold."
    )

    require(
        threshold
        == metadata["locked_configuration"]["threshold"],
        "Test evaluation threshold mismatch."
    )

    print("Configuration fingerprint: PASSED")

    print("Threshold strategy: maximum_f2")

    print("Locked threshold:", repr(threshold))

    return threshold, configuration_hash


# ============================================================
# LOAD FROZEN TEST PREDICTIONS
# ============================================================

def load_test_predictions(metadata, threshold):

    print("\nLOADING FROZEN TEST PREDICTIONS")
    print("=" * 60)

    prediction_hash = calculate_file_hash(
        PREDICTIONS_PATH
    )

    require(
        prediction_hash
        == metadata["test_predictions_sha256"],
        "Test prediction fingerprint mismatch."
    )

    require(
        prediction_hash
        == metadata["artifact_sha256"]["test_predictions.npz"],
        "Prediction artifact fingerprint mismatch."
    )

    required_keys = {

        "subject_id",

        "stay_id",

        "y_true",

        "probabilities",

        "predictions",

        "threshold"
    }

    with np.load(
        PREDICTIONS_PATH,
        allow_pickle=False
    ) as data:

        require(
            required_keys.issubset(data.files),
            "Missing required prediction arrays."
        )

        subject_ids = data["subject_id"].copy()

        stay_ids = data["stay_id"].copy()

        y_true = data["y_true"].copy()

        probabilities = data["probabilities"].copy()

        predictions = data["predictions"].copy()

        saved_threshold = float(
            data["threshold"].item()
        )

    arrays = [

        subject_ids,

        stay_ids,

        y_true,

        probabilities,

        predictions
    ]

    for array in arrays:

        require(
            array.ndim == 1,
            "Prediction arrays must be one-dimensional."
        )

        require(
            len(array) == EXPECTED_STAYS,
            "Prediction array length mismatch."
        )

        require(
            np.isfinite(array).all(),
            "Non-finite prediction data detected."
        )

    require(
        np.issubdtype(
            subject_ids.dtype,
            np.integer
        ),
        "Patient identifiers must be integers."
    )

    require(
        np.issubdtype(
            stay_ids.dtype,
            np.integer
        ),
        "Stay identifiers must be integers."
    )

    require(
        len(np.unique(stay_ids))
        == EXPECTED_STAYS,
        "Duplicate ICU stay identifiers."
    )

    require(
        len(np.unique(subject_ids))
        == EXPECTED_PATIENTS,
        "Unexpected unique patient count."
    )

    require(
        np.isin(y_true, [0, 1]).all(),
        "Invalid mortality labels."
    )

    require(
        np.isin(predictions, [0, 1]).all(),
        "Invalid binary predictions."
    )

    require(
        int(y_true.sum())
        == EXPECTED_MORTALITY,
        "Unexpected mortality count."
    )

    require(
        int((y_true == 0).sum())
        == EXPECTED_SURVIVAL,
        "Unexpected survival count."
    )

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        "Invalid probability values."
    )

    require(
        saved_threshold == threshold,
        "Saved prediction threshold mismatch."
    )

    expected_predictions = (

        probabilities >= threshold

    ).astype(int)

    require(
        np.array_equal(
            predictions,
            expected_predictions
        ),
        "Saved classifications do not match locked threshold."
    )

    print("Prediction fingerprint: PASSED")

    print("Prediction array validation: PASSED")

    print("Locked classification consistency: PASSED")

    print(f"ICU stays: {len(y_true):,}")

    print(
        f"Unique patients: "
        f"{len(np.unique(subject_ids)):,}"
    )

    print(f"Mortality cases: {int(y_true.sum()):,}")

    print(
        f"Survival cases: "
        f"{int((y_true == 0).sum()):,}"
    )

    return (

        subject_ids,

        stay_ids,

        y_true.astype(int),

        probabilities.astype(float),

        predictions.astype(int),

        prediction_hash
    )


# ============================================================
# CALCULATE EVALUATION METRICS
# ============================================================

def calculate_all_metrics(

    y_true,

    probabilities,

    predictions,

    training_prevalence
):

    classification = (

        calculate_classification_metrics(

            y_true,

            predictions
        )
    )

    probability = (

        calculate_probability_metrics(

            y_true,

            probabilities
        )
    )

    _, uniform_ece, uniform_mce = (

        create_calibration_table(

            y_true,

            probabilities,

            strategy="uniform",

            n_bins=N_CALIBRATION_BINS
        )
    )

    _, quantile_ece, quantile_mce = (

        create_calibration_table(

            y_true,

            probabilities,

            strategy="quantile",

            n_bins=N_CALIBRATION_BINS
        )
    )

    baseline_brier = float(

        np.mean(

            (y_true - training_prevalence) ** 2
        )
    )

    require(
        baseline_brier > 0,
        "Invalid baseline Brier score."
    )

    brier_skill_score = (

        1 - probability["brier_score"]
        / baseline_brier
    )

    all_metrics = {

        **classification,

        **probability,

        "uniform_ece": uniform_ece,

        "uniform_mce": uniform_mce,

        "quantile_ece": quantile_ece,

        "quantile_mce": quantile_mce,

        "brier_skill_score":
            float(brier_skill_score)
    }

    return {

        metric: float(all_metrics[metric])

        for metric in METRIC_COLUMNS
    }


# ============================================================
# VERIFY ORIGINAL POINT ESTIMATES
# ============================================================

def validate_original_metrics(

    metadata,

    y_true,

    probabilities,

    predictions,

    training_prevalence
):

    print("\nORIGINAL TEST METRIC VERIFICATION")
    print("=" * 60)

    calculated = calculate_all_metrics(

        y_true,

        probabilities,

        predictions,

        training_prevalence
    )

    original = {

        **metadata["classification_metrics"],

        **metadata["probability_metrics"],

        **metadata["calibration_metrics"],

        "brier_skill_score":

            metadata["baseline_comparison"]
            ["brier_skill_score"]
    }

    for metric in METRIC_COLUMNS:

        require(
            metric in original,
            f"Original metric missing: {metric}"
        )

        require(
            np.isclose(

                calculated[metric],

                float(original[metric]),

                rtol=0,

                atol=1e-10
            ),

            f"Original metric mismatch: {metric}"
        )

        print(
            f"{metric:<35}"
            f"{calculated[metric]:.8f}  PASSED"
        )

    classification = (

        calculate_classification_metrics(

            y_true,

            predictions
        )
    )

    expected_counts = {

        "true_negatives": 6512,

        "false_positives": 2759,

        "false_negatives": 334,

        "true_positives": 760
    }

    for metric, expected in expected_counts.items():

        require(
            classification[metric] == expected,
            f"Confusion matrix mismatch: {metric}"
        )

    print("\nConfusion matrix verification: PASSED")

    print("Original point estimates: PASSED")

    return calculated


# ============================================================
# BUILD PATIENT CLUSTERS
# ============================================================

def build_patient_clusters(subject_ids):

    print("\nBUILDING PATIENT CLUSTERS")
    print("=" * 60)

    unique_patients, inverse, counts = np.unique(

        subject_ids,

        return_inverse=True,

        return_counts=True
    )

    sorted_indices = np.argsort(

        inverse,

        kind="stable"
    )

    split_positions = np.cumsum(
        counts
    )[:-1]

    patient_clusters = np.split(

        sorted_indices,

        split_positions
    )

    require(
        len(patient_clusters)
        == EXPECTED_PATIENTS,
        "Patient cluster count mismatch."
    )

    require(
        sum(map(len, patient_clusters))
        == EXPECTED_STAYS,
        "Patient cluster coverage mismatch."
    )

    require(
        np.array_equal(

            np.sort(
                np.concatenate(patient_clusters)
            ),

            np.arange(EXPECTED_STAYS)
        ),

        "Patient clusters do not cover all test stays."
    )

    for patient, cluster in zip(

        unique_patients,

        patient_clusters
    ):

        require(
            np.all(
                subject_ids[cluster] == patient
            ),
            "Invalid patient cluster membership."
        )

    cluster_summary = {

        "unique_patients": int(
            len(unique_patients)
        ),

        "total_stays": int(
            len(subject_ids)
        ),

        "single_stay_patients": int(
            (counts == 1).sum()
        ),

        "multiple_stay_patients": int(
            (counts > 1).sum()
        ),

        "maximum_stays_per_patient": int(
            counts.max()
        ),

        "mean_stays_per_patient": float(
            counts.mean()
        )
    }

    for key, value in cluster_summary.items():

        print(f"{key:<35}{value}")

    print("Patient cluster validation: PASSED")

    return patient_clusters, cluster_summary


# ============================================================
# PATIENT-CLUSTERED BOOTSTRAP
# ============================================================

def run_bootstrap(

    patient_clusters,

    y_true,

    probabilities,

    predictions,

    training_prevalence
):

    print("\nPATIENT-CLUSTERED BOOTSTRAP")
    print("=" * 60)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    n_patients = len(
        patient_clusters
    )

    results = []

    invalid_iterations = []

    start_time = time.perf_counter()

    print(f"Bootstrap iterations: {N_BOOTSTRAP:,}")

    print(f"Patients per iteration: {n_patients:,}")

    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    print(f"Random seed: {RANDOM_STATE}")

    for iteration in range(
        1,
        N_BOOTSTRAP + 1
    ):

        # Sample patient cluster positions
        # with replacement.

        sampled_patients = rng.integers(

            low=0,

            high=n_patients,

            size=n_patients
        )

        # Include every ICU stay associated
        # with each sampled patient.
        #
        # Repeated patients contribute their
        # complete cluster repeatedly.

        sampled_indices = np.concatenate([

            patient_clusters[index]

            for index in sampled_patients
        ])

        bootstrap_y = y_true[
            sampled_indices
        ]

        bootstrap_probabilities = probabilities[
            sampled_indices
        ]

        bootstrap_predictions = predictions[
            sampled_indices
        ]

        # ROC-AUC is undefined when only one
        # outcome class is present.

        if np.unique(bootstrap_y).size != 2:

            invalid_iterations.append({

                "iteration": iteration,

                "reason": "single_outcome_class"
            })

            continue

        metrics = calculate_all_metrics(

            bootstrap_y,

            bootstrap_probabilities,

            bootstrap_predictions,

            training_prevalence
        )

        require(
            np.isfinite(
                list(metrics.values())
            ).all(),
            f"Non-finite metric at iteration {iteration}."
        )

        results.append({

            "iteration": iteration,

            "sampled_patient_draws": n_patients,

            "unique_sampled_patients": int(
                np.unique(sampled_patients).size
            ),

            "sampled_icu_stays": int(
                len(sampled_indices)
            ),

            "sampled_mortality_cases": int(
                bootstrap_y.sum()
            ),

            **metrics
        })

        if iteration == 1 or iteration % 100 == 0:

            elapsed = (
                time.perf_counter()
                - start_time
            )

            print(

                f"Iteration "
                f"{iteration:>4}/{N_BOOTSTRAP} | "

                f"Valid: {len(results):>4} | "

                f"Elapsed: {elapsed:.1f}s"
            )

    elapsed_seconds = float(

        time.perf_counter()
        - start_time
    )

    bootstrap_df = pd.DataFrame(
        results
    )

    require(
        len(bootstrap_df) >= 0.99 * N_BOOTSTRAP,
        "Too many invalid bootstrap iterations."
    )

    require(
        len(bootstrap_df)
        + len(invalid_iterations)
        == N_BOOTSTRAP,
        "Bootstrap iteration accounting mismatch."
    )

    print("\nBOOTSTRAP SAMPLING COMPLETED")
    print("=" * 60)

    print(f"Requested iterations: {N_BOOTSTRAP:,}")

    print(f"Valid iterations: {len(bootstrap_df):,}")

    print(f"Invalid iterations: {len(invalid_iterations):,}")

    print(
        f"Elapsed time: "
        f"{elapsed_seconds:.2f} seconds"
    )

    print(
        f"Mean sampled ICU stays: "
        f"{bootstrap_df['sampled_icu_stays'].mean():.2f}"
    )

    print(
        f"Minimum sampled ICU stays: "
        f"{bootstrap_df['sampled_icu_stays'].min()}"
    )

    print(
        f"Maximum sampled ICU stays: "
        f"{bootstrap_df['sampled_icu_stays'].max()}"
    )

    return (

        bootstrap_df,

        invalid_iterations,

        elapsed_seconds
    )


# ============================================================
# CALCULATE PERCENTILE CONFIDENCE INTERVALS
# ============================================================

def calculate_confidence_intervals(

    bootstrap_df,

    point_estimates
):

    print("\n95% BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 60)

    alpha = 1 - CONFIDENCE_LEVEL

    lower_percentile = 100 * alpha / 2

    upper_percentile = 100 * (
        1 - alpha / 2
    )

    rows = []

    for metric in METRIC_COLUMNS:

        values = bootstrap_df[
            metric
        ].to_numpy(dtype=float)

        lower, upper = np.percentile(

            values,

            [

                lower_percentile,

                upper_percentile
            ]
        )

        point = float(
            point_estimates[metric]
        )

        bootstrap_mean = float(
            values.mean()
        )

        bootstrap_std = float(
            values.std(ddof=1)
        )

        rows.append({

            "metric": metric,

            "point_estimate": point,

            "bootstrap_mean": bootstrap_mean,

            "bootstrap_median": float(
                np.median(values)
            ),

            "bootstrap_standard_error":
                bootstrap_std,

            "bootstrap_bias":
                bootstrap_mean - point,

            "ci_lower": float(lower),

            "ci_upper": float(upper),

            "ci_width": float(
                upper - lower
            ),

            "confidence_level":
                CONFIDENCE_LEVEL,

            "valid_iterations":
                int(len(values)),

            "point_inside_interval":
                bool(lower <= point <= upper)
        })

    summary = pd.DataFrame(rows)

    require(
        (
            summary["ci_lower"]
            <= summary["ci_upper"]
        ).all(),
        "Invalid confidence interval bounds."
    )

    print(

        summary[

            [

                "metric",

                "point_estimate",

                "bootstrap_standard_error",

                "ci_lower",

                "ci_upper"
            ]

        ].round(6).to_string(index=False)
    )

    return summary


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
# PERFORMANCE CONFIDENCE INTERVAL FOREST PLOT
# ============================================================

def plot_performance_forest(summary):

    selected_metrics = [

        "roc_auc",

        "average_precision",

        "accuracy",

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy",

        "negative_predictive_value"
    ]

    labels = [

        "ROC-AUC",

        "Average precision",

        "Accuracy",

        "Precision",

        "Recall",

        "Specificity",

        "F1 score",

        "F2 score",

        "Balanced accuracy",

        "Negative predictive value"
    ]

    table = summary.set_index(
        "metric"
    ).loc[selected_metrics]

    positions = np.arange(
        len(table)
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    # Plot interval bounds separately.
    # This also supports percentile intervals
    # that do not contain the point estimate.

    ax.hlines(

        positions,

        table["ci_lower"],

        table["ci_upper"],

        color="steelblue",

        linewidth=2
    )

    ax.scatter(

        table["point_estimate"],

        positions,

        color="darkblue",

        s=55,

        zorder=3,

        label="Original test estimate"
    )

    for index, (_, row) in enumerate(
        table.iterrows()
    ):

        ax.text(

            1.02,

            index,

            (
                f"{row['point_estimate']:.4f} "
                f"[{row['ci_lower']:.4f}, "
                f"{row['ci_upper']:.4f}]"
            ),

            va="center",

            fontsize=9
        )

    ax.set_yticks(
        positions,
        labels
    )

    ax.invert_yaxis()

    ax.set_xlim(
        0,
        1.38
    )

    ax.set_xticks(
        np.linspace(0, 1, 6)
    )

    ax.set_xlabel("Performance score")

    ax.set_title(

        "V3.1 Random Forest\n"

        "Patient-Clustered Bootstrap "
        "95% Confidence Intervals"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.legend(
        loc="lower left"
    )

    return save_figure(

        fig,

        "performance_confidence_intervals.png"
    )


# ============================================================
# PROBABILITY METRIC CONFIDENCE INTERVALS
# ============================================================

def plot_probability_intervals(summary):

    selected_metrics = [

        "brier_score",

        "log_loss",

        "uniform_ece",

        "quantile_ece",

        "calibration_bias",

        "brier_skill_score"
    ]

    labels = [

        "Brier score",

        "Log loss",

        "Uniform ECE",

        "Quantile ECE",

        "Calibration bias",

        "Brier Skill Score"
    ]

    table = summary.set_index(
        "metric"
    ).loc[selected_metrics]

    fig, axes = plt.subplots(

        3,

        2,

        figsize=(12, 9)
    )

    for ax, metric, label in zip(

        axes.ravel(),

        selected_metrics,

        labels
    ):

        row = table.loc[metric]

        lower = row["ci_lower"]

        upper = row["ci_upper"]

        point = row["point_estimate"]

        ax.hlines(

            0,

            lower,

            upper,

            color="steelblue",

            linewidth=3
        )

        ax.scatter(

            point,

            0,

            color="darkblue",

            s=70,

            zorder=3
        )

        minimum = min(lower, point)

        maximum = max(upper, point)

        margin = max(

            (maximum - minimum) * 0.25,

            0.0001
        )

        ax.set_xlim(

            minimum - margin,

            maximum + margin
        )

        ax.set_ylim(-1, 1)

        ax.set_yticks([])

        ax.set_title(label)

        ax.set_xlabel(

            f"{point:.5f} "

            f"[{lower:.5f}, {upper:.5f}]"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

    fig.suptitle(

        "Probability and Calibration Metrics\n"

        "Patient-Clustered 95% Confidence Intervals",

        fontsize=14
    )

    return save_figure(

        fig,

        "probability_confidence_intervals.png"
    )


# ============================================================
# INDIVIDUAL BOOTSTRAP DISTRIBUTION PLOTS
# ============================================================

def plot_bootstrap_distribution(

    bootstrap_df,

    summary,

    metric
):

    row = summary.set_index(
        "metric"
    ).loc[metric]

    values = bootstrap_df[
        metric
    ].to_numpy()

    point = row["point_estimate"]

    lower = row["ci_lower"]

    upper = row["ci_upper"]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.hist(

        values,

        bins=40,

        color="steelblue",

        edgecolor="white",

        alpha=0.8,

        label="Bootstrap estimates"
    )

    ax.axvspan(

        lower,

        upper,

        color="green",

        alpha=0.08
    )

    ax.axvline(

        point,

        color="black",

        linewidth=2,

        label=f"Point estimate: {point:.5f}"
    )

    ax.axvline(

        lower,

        color="red",

        linestyle="--",

        linewidth=1.8,

        label=f"Lower 95% CI: {lower:.5f}"
    )

    ax.axvline(

        upper,

        color="red",

        linestyle="--",

        linewidth=1.8,

        label=f"Upper 95% CI: {upper:.5f}"
    )

    ax.set_xlabel(

        metric.replace(
            "_",
            " "
        ).title()
    )

    ax.set_ylabel(
        "Bootstrap frequency"
    )

    ax.set_title(

        "V3.1 Random Forest\n"

        f"Bootstrap Distribution — "
        f"{metric.replace('_', ' ').title()}"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    return save_figure(

        fig,

        f"bootstrap_distribution_{metric}.png"
    )


# ============================================================
# BOOTSTRAP SAMPLE SIZE DISTRIBUTION
# ============================================================

def plot_sample_size_distribution(
    bootstrap_df
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.hist(

        bootstrap_df["sampled_icu_stays"],

        bins=35,

        color="steelblue",

        edgecolor="white",

        alpha=0.8
    )

    ax.axvline(

        EXPECTED_STAYS,

        color="red",

        linestyle="--",

        linewidth=2,

        label=f"Original ICU stays: {EXPECTED_STAYS:,}"
    )

    ax.set_xlabel(
        "ICU stays per bootstrap sample"
    )

    ax.set_ylabel("Frequency")

    ax.set_title(

        "Patient-Clustered Bootstrap\n"

        "Sample Size Distribution"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    return save_figure(

        fig,

        "bootstrap_sample_size_distribution.png"
    )


# ============================================================
# GENERATE ALL VISUALISATIONS
# ============================================================

def generate_visualisations(

    bootstrap_df,

    summary
):

    print("\nGENERATING BOOTSTRAP GRAPHS")
    print("=" * 60)

    paths = [

        plot_performance_forest(
            summary
        ),

        plot_probability_intervals(
            summary
        ),

        plot_sample_size_distribution(
            bootstrap_df
        )
    ]

    distribution_metrics = [

        "roc_auc",

        "average_precision",

        "recall",

        "precision",

        "f2_score",

        "balanced_accuracy",

        "brier_score",

        "uniform_ece",

        "quantile_ece",

        "brier_skill_score"
    ]

    for metric in distribution_metrics:

        paths.append(

            plot_bootstrap_distribution(

                bootstrap_df,

                summary,

                metric
            )
        )

    return paths


# ============================================================
# SAVE BOOTSTRAP RESULTS
# ============================================================

def save_bootstrap_results(

    metadata,

    metadata_hash,

    configuration_hash,

    prediction_hash,

    threshold,

    training_prevalence,

    cluster_summary,

    point_estimates,

    bootstrap_df,

    summary,

    invalid_iterations,

    elapsed_seconds,

    plot_paths
):

    print("\nSAVING BOOTSTRAP RESULTS")
    print("=" * 60)

    distributions_path = (

        OUTPUT_DIR

        / "bootstrap_distributions.csv"
    )

    summary_path = (

        OUTPUT_DIR

        / "bootstrap_confidence_intervals.csv"
    )

    invalid_path = (

        OUTPUT_DIR

        / "invalid_bootstrap_iterations.csv"
    )

    bootstrap_df.to_csv(

        distributions_path,

        index=False,

        float_format="%.17g"
    )

    summary.to_csv(

        summary_path,

        index=False,

        float_format="%.17g"
    )

    pd.DataFrame(

        invalid_iterations,

        columns=[
            "iteration",
            "reason"
        ]

    ).to_csv(

        invalid_path,

        index=False
    )

    primary_metrics = [

        "roc_auc",

        "average_precision",

        "recall",

        "precision",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy",

        "brier_score",

        "log_loss",

        "brier_skill_score"
    ]

    primary_summary = (

        summary.set_index("metric")

        .loc[primary_metrics]

        .reset_index()
    )

    primary_path = (

        OUTPUT_DIR

        / "primary_metric_confidence_intervals.csv"
    )

    primary_summary.to_csv(

        primary_path,

        index=False,

        float_format="%.17g"
    )

    artifact_paths = [

        distributions_path,

        summary_path,

        invalid_path,

        primary_path,

        *plot_paths
    ]

    # Verify source artifacts remain unchanged.

    require(

        calculate_file_hash(METADATA_PATH)
        == metadata_hash,

        "Source evaluation metadata changed."
    )

    require(

        calculate_file_hash(PREDICTIONS_PATH)
        == prediction_hash,

        "Source test predictions changed."
    )

    require(

        calculate_file_hash(CONFIG_PATH)
        == configuration_hash,

        "Locked configuration changed."
    )

    for filename, expected in metadata[
        "artifact_sha256"
    ].items():

        require(

            calculate_file_hash(
                TEST_EVALUATION_DIR / filename
            ) == expected,

            f"Source artifact changed: {filename}"
        )

    artifact_hashes = {

        path.name: calculate_file_hash(path)

        for path in artifact_paths
    }

    bootstrap_metadata = {

        "bootstrap_version": "1.0",

        "experiment_version": "v3_1",

        "experiment_id": EXPERIMENT_ID,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "evaluation_status": "completed",

        "evaluation_type":
            "patient_clustered_bootstrap",

        "research_only": True,

        "clinical_validation_completed": False,

        "source_artifacts": {

            "test_evaluation_metadata":
                METADATA_PATH.name,

            "test_evaluation_metadata_sha256":
                metadata_hash,

            "test_predictions_filename":
                PREDICTIONS_PATH.name,

            "test_predictions_sha256":
                prediction_hash,

            "locked_configuration_sha256":
                configuration_hash,

            "model_sha256":
                EXPECTED_MODEL_SHA256
        },

        "model_configuration": {

            "model_name":
                "random_forest",

            "probability_method":
                "uncalibrated",

            "threshold_strategy":
                "maximum_f2",

            "locked_threshold":
                threshold
        },

        "dataset": {

            "evaluation_split":
                "testing",

            "total_stays":
                EXPECTED_STAYS,

            "unique_patients":
                EXPECTED_PATIENTS,

            "mortality_cases":
                EXPECTED_MORTALITY,

            "survival_cases":
                EXPECTED_SURVIVAL,

            "dataset_sha256":
                metadata["dataset"]["sha256"],

            "split_manifest_sha256":

                metadata["dataset"]
                ["split_manifest_sha256"],

            "cluster_summary":
                cluster_summary
        },

        "bootstrap_configuration": {

            "method":
                "patient_clustered_percentile_bootstrap",

            "sampling_unit":
                "subject_id",

            "evaluation_unit":
                "icu_stay",

            "sampling_with_replacement":
                True,

            "patients_per_iteration":
                EXPECTED_PATIENTS,

            "requested_iterations":
                N_BOOTSTRAP,

            "valid_iterations":
                int(len(bootstrap_df)),

            "invalid_iterations":
                int(len(invalid_iterations)),

            "confidence_level":
                CONFIDENCE_LEVEL,

            "lower_percentile":
                2.5,

            "upper_percentile":
                97.5,

            "random_seed":
                RANDOM_STATE,

            "random_generator":
                "numpy.default_rng",

            "calibration_bins":
                N_CALIBRATION_BINS,

            "training_prevalence_baseline":
                training_prevalence
        },

        "bootstrap_sampling_summary": {

            "mean_sampled_stays": float(

                bootstrap_df[
                    "sampled_icu_stays"
                ].mean()
            ),

            "minimum_sampled_stays": int(

                bootstrap_df[
                    "sampled_icu_stays"
                ].min()
            ),

            "maximum_sampled_stays": int(

                bootstrap_df[
                    "sampled_icu_stays"
                ].max()
            ),

            "mean_unique_sampled_patients": float(

                bootstrap_df[
                    "unique_sampled_patients"
                ].mean()
            ),

            "elapsed_seconds":
                elapsed_seconds
        },

        "original_point_estimates":
            point_estimates,

        "confidence_intervals":
            summary.to_dict(orient="records"),

        "validation_checks": {

            "source_metadata_fingerprint_passed":
                True,

            "source_artifact_fingerprints_passed":
                True,

            "configuration_fingerprint_passed":
                True,

            "prediction_fingerprint_passed":
                True,

            "prediction_array_validation_passed":
                True,

            "locked_classification_consistency_passed":
                True,

            "original_point_estimates_verified":
                True,

            "patient_cluster_validation_passed":
                True,

            "source_artifacts_unchanged":
                True
        },

        "evaluation_constraints": {

            "model_loaded":
                False,

            "model_retrained":
                False,

            "new_predictions_generated":
                False,

            "threshold_changed":
                False,

            "probability_recalibrated":
                False,

            "database_accessed":
                False,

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

            "matplotlib_version":
                matplotlib.__version__
        },

        "source_code_sha256":
            calculate_file_hash(
                Path(__file__)
            ),

        "artifact_sha256":
            artifact_hashes,

        "limitations": [

            "Confidence intervals quantify sampling "
            "uncertainty conditional on the frozen model.",

            "Model training and threshold selection "
            "uncertainty are not included.",

            "Patient clusters are assumed to be "
            "independent sampling units.",

            "Multiple ICU stays from the same patient "
            "are resampled together.",

            "Percentile bootstrap intervals are "
            "approximate marginal confidence intervals.",

            "Intervals are not adjusted for multiple "
            "metric comparisons.",

            "Calibration error intervals depend on "
            "binning and sparse probability groups.",

            "Quantile calibration bins are recalculated "
            "within each bootstrap sample.",

            "Single-class bootstrap samples are "
            "excluded and recorded.",

            "The original V3 test split was previously "
            "examined.",

            "Retrospective internal validation does "
            "not establish clinical utility or safety."
        ]
    }

    metadata_path = (

        OUTPUT_DIR

        / "bootstrap_metadata.json"
    )

    save_json(

        bootstrap_metadata,

        metadata_path
    )

    bootstrap_metadata_hash = (

        calculate_file_hash(
            metadata_path
        )
    )

    hash_path = (

        OUTPUT_DIR

        / "bootstrap_metadata.sha256"
    )

    hash_path.write_text(

        bootstrap_metadata_hash + "\n",

        encoding="utf-8"
    )

    for path in artifact_paths:

        print("Saved:", path)

    print("Metadata:", metadata_path)

    print("Metadata fingerprint:", hash_path)

    print(
        "Metadata SHA256:",
        bootstrap_metadata_hash
    )


# ============================================================
# DISPLAY FINAL RESEARCH RESULTS
# ============================================================

def display_final_summary(summary):

    print("\nFINAL BOOTSTRAP RESEARCH RESULTS")
    print("=" * 75)

    primary_metrics = [

        "roc_auc",

        "average_precision",

        "recall",

        "precision",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy",

        "brier_score",

        "log_loss",

        "brier_skill_score"
    ]

    table = summary.set_index(
        "metric"
    )

    for metric in primary_metrics:

        row = table.loc[metric]

        print(

            f"{metric:<25}"

            f"{row['point_estimate']:.6f} "

            f"(95% CI: "

            f"{row['ci_lower']:.6f} - "

            f"{row['ci_upper']:.6f})"
        )


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(

        "\nMIMIC-IV V3.1 "

        "PATIENT-CLUSTERED BOOTSTRAP EVALUATION"
    )

    print("=" * 75)

    # Preserve any previous bootstrap evaluation.

    if OUTPUT_DIR.exists():

        raise FileExistsError(

            f"Bootstrap output directory already exists:\n"

            f"{OUTPUT_DIR}\n"

            "Inspect and preserve existing results."
        )

    metadata, metadata_hash = (

        validate_test_evaluation()
    )

    threshold, configuration_hash = (

        validate_locked_configuration(
            metadata
        )
    )

    (

        subject_ids,

        stay_ids,

        y_true,

        probabilities,

        predictions,

        prediction_hash

    ) = load_test_predictions(

        metadata,

        threshold
    )

    training_prevalence = float(

        metadata["baseline_comparison"]

        ["training_mortality_prevalence"]
    )

    require(
        0 < training_prevalence < 1,
        "Invalid training prevalence baseline."
    )

    point_estimates = validate_original_metrics(

        metadata,

        y_true,

        probabilities,

        predictions,

        training_prevalence
    )

    patient_clusters, cluster_summary = (

        build_patient_clusters(
            subject_ids
        )
    )

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=False
    )

    (

        bootstrap_df,

        invalid_iterations,

        elapsed_seconds

    ) = run_bootstrap(

        patient_clusters,

        y_true,

        probabilities,

        predictions,

        training_prevalence
    )

    summary = calculate_confidence_intervals(

        bootstrap_df,

        point_estimates
    )

    plot_paths = generate_visualisations(

        bootstrap_df,

        summary
    )

    save_bootstrap_results(

        metadata,

        metadata_hash,

        configuration_hash,

        prediction_hash,

        threshold,

        training_prevalence,

        cluster_summary,

        point_estimates,

        bootstrap_df,

        summary,

        invalid_iterations,

        elapsed_seconds,

        plot_paths
    )

    display_final_summary(
        summary
    )

    print("\n" + "=" * 75)

    print(
        "PATIENT-CLUSTERED BOOTSTRAP COMPLETED"
    )

    print("=" * 75)

    print("Experiment:", EXPERIMENT_ID)

    print(f"Requested iterations: {N_BOOTSTRAP:,}")

    print(f"Valid iterations: {len(bootstrap_df):,}")

    print(f"Invalid iterations: {len(invalid_iterations):,}")

    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    print("Sampling unit: subject_id")

    print("Evaluation unit: ICU stay")

    print("Locked threshold:", repr(threshold))

    print("Model loaded: NO")

    print("Model retrained: NO")

    print("New predictions generated: NO")

    print("Threshold changed: NO")

    print("Probability recalibrated: NO")

    print("Database accessed: NO")

    print("Source evaluation artifacts unchanged: YES")

    print("Results directory:", OUTPUT_DIR)

    print(

        "Ready for Phase 9.4.8 "

        "Final Model Configuration."
    )


if __name__ == "__main__":
    main()
