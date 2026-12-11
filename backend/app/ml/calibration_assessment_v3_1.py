
import json

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

from app.ml.threshold_optimization_v3_1 import (
    EXPERIMENT_ID,
    EXPERIMENT_PATH,
    MODEL_NAME,
    load_experiment_metadata,
    load_model,
    load_validation_dataset
)


# ============================================================
# CONFIGURATION
# ============================================================

N_BINS = 10

OUTPUT_DIR = (
    EXPERIMENT_PATH /
    "calibration_assessment"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# VALIDATE PROBABILITIES
# ============================================================

def validate_probabilities(
    y_true,
    probabilities
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if y_true.ndim != 1 or probabilities.ndim != 1:

        raise ValueError(
            "Expected one-dimensional arrays."
        )

    if len(y_true) != len(probabilities):

        raise ValueError(
            "Target and prediction lengths differ."
        )

    if len(y_true) == 0:

        raise ValueError(
            "Empty validation dataset."
        )

    if set(np.unique(y_true)) != {0, 1}:

        raise ValueError(
            "Both target classes are required."
        )

    if not np.all(
        np.isfinite(probabilities)
    ):

        raise ValueError(
            "Non-finite probabilities detected."
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    print("Probability validation: PASSED")


# ============================================================
# CREATE CALIBRATION TABLE
# ============================================================

def create_calibration_table(
    y_true,
    probabilities,
    n_bins=10,
    strategy="uniform"
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities
    )

    if strategy == "uniform":

        bin_edges = np.linspace(
            0.0,
            1.0,
            n_bins + 1
        )

    elif strategy == "quantile":

        bin_edges = np.unique(

            np.quantile(

                probabilities,

                np.linspace(
                    0,
                    1,
                    n_bins + 1
                )
            )
        )

        if len(bin_edges) < 2:

            bin_edges = np.array(
                [0.0, 1.0]
            )

        else:

            bin_edges[0] = 0.0

            bin_edges[-1] = 1.0

    else:

        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    # Assign each probability to one bin.

    bin_ids = np.searchsorted(

        bin_edges[1:-1],

        probabilities,

        side="right"
    )

    records = []

    total_records = len(y_true)

    for index in range(
        len(bin_edges) - 1
    ):

        mask = bin_ids == index

        count = int(mask.sum())

        if count == 0:

            continue

        mean_probability = float(
            probabilities[mask].mean()
        )

        observed_mortality = float(
            y_true[mask].mean()
        )

        mortality_cases = int(
            y_true[mask].sum()
        )

        calibration_gap = (
            mean_probability
            - observed_mortality
        )

        absolute_error = abs(
            calibration_gap
        )

        weight = (
            count / total_records
        )

        records.append({

            "bin": index + 1,

            "lower_bound":
                float(bin_edges[index]),

            "upper_bound":
                float(bin_edges[index + 1]),

            "patient_stays": count,

            "mortality_cases":
                mortality_cases,

            "mean_predicted_probability":
                mean_probability,

            "observed_mortality_rate":
                observed_mortality,

            "calibration_gap":
                calibration_gap,

            "absolute_calibration_error":
                absolute_error,

            "bin_weight": weight,

            "weighted_calibration_error":
                weight * absolute_error
        })

    table = pd.DataFrame(records)

    if int(
        table["patient_stays"].sum()
    ) != total_records:

        raise ValueError(
            "Calibration bin coverage failed."
        )

    return table


# ============================================================
# CALCULATE CALIBRATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    uniform_table,
    quantile_table
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities
    )

    observed_rate = float(
        y_true.mean()
    )

    mean_probability = float(
        probabilities.mean()
    )

    brier = float(

        brier_score_loss(
            y_true,
            probabilities
        )
    )

    # Descriptive prevalence-based reference.
    # Uses validation prevalence.

    baseline_probabilities = np.full(

        len(y_true),

        observed_rate,

        dtype=float
    )

    baseline_brier = float(

        brier_score_loss(

            y_true,

            baseline_probabilities
        )
    )

    brier_skill_score = (

        1 - brier / baseline_brier

        if baseline_brier > 0

        else None
    )

    return {

        "validation_stays":
            len(y_true),

        "mortality_cases":
            int(y_true.sum()),

        "observed_mortality_rate":
            observed_rate,

        "mean_predicted_probability":
            mean_probability,

        "calibration_bias":
            mean_probability - observed_rate,

        "brier_score":
            brier,

        "baseline_brier_score":
            baseline_brier,

        "brier_skill_score":
            brier_skill_score,

        "log_loss":
            float(
                log_loss(
                    y_true,
                    probabilities,
                    labels=[0, 1]
                )
            ),

        "roc_auc":
            float(
                roc_auc_score(
                    y_true,
                    probabilities
                )
            ),

        "average_precision":
            float(
                average_precision_score(
                    y_true,
                    probabilities
                )
            ),

        "uniform_ece":
            float(
                uniform_table[
                    "weighted_calibration_error"
                ].sum()
            ),

        "uniform_mce":
            float(
                uniform_table[
                    "absolute_calibration_error"
                ].max()
            ),

        "quantile_ece":
            float(
                quantile_table[
                    "weighted_calibration_error"
                ].sum()
            ),

        "quantile_mce":
            float(
                quantile_table[
                    "absolute_calibration_error"
                ].max()
            )
    }


# ============================================================
# CREATE CALIBRATION CURVE
# ============================================================

def create_calibration_plot(
    table,
    strategy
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

        label="V3.1 Random Forest"
    )

    for _, row in table.iterrows():

        ax.annotate(

            f"n={int(row['patient_stays'])}",

            (
                row[
                    "mean_predicted_probability"
                ],

                row[
                    "observed_mortality_rate"
                ]
            ),

            xytext=(5, 7),

            textcoords="offset points",

            fontsize=8
        )

    ax.set_xlabel(
        "Mean predicted mortality probability"
    )

    ax.set_ylabel(
        "Observed mortality rate"
    )

    ax.set_title(

        "V3.1 Random Forest Calibration\n"

        f"{strategy.title()} Binning"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1)

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    output_path = (

        OUTPUT_DIR /

        f"calibration_curve_{strategy}.png"
    )

    fig.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ============================================================
# CREATE PROBABILITY DISTRIBUTION PLOT
# ============================================================

def create_probability_distribution(
    y_true,
    probabilities
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities
    )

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

        alpha=0.6,

        density=True,

        label="Survival"
    )

    ax.hist(

        probabilities[y_true == 1],

        bins=bins,

        alpha=0.6,

        density=True,

        label="Mortality"
    )

    ax.set_xlabel(
        "Predicted mortality probability"
    )

    ax.set_ylabel(
        "Probability density"
    )

    ax.set_title(

        "V3.1 Random Forest\n"

        "Predicted Probability Distribution"
    )

    ax.set_xlim(0, 1)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    output_path = (

        OUTPUT_DIR /

        "probability_distribution.png"
    )

    fig.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ============================================================
# PRINT CALIBRATION METRICS
# ============================================================

def print_metrics(metrics):

    print("\nCALIBRATION METRICS")

    print("=" * 60)

    for name, value in metrics.items():

        if value is None:

            print(f"{name}: N/A")

        elif isinstance(value, int):

            print(f"{name}: {value:,}")

        else:

            print(f"{name}: {value:.8f}")

    observed = metrics[
        "observed_mortality_rate"
    ]

    predicted = metrics[
        "mean_predicted_probability"
    ]

    bias = metrics[
        "calibration_bias"
    ]

    print("\nOVERALL CALIBRATION ANALYSIS")

    print("=" * 60)

    print(
        f"Observed mortality: "
        f"{observed * 100:.4f}%"
    )

    print(
        f"Mean predicted mortality: "
        f"{predicted * 100:.4f}%"
    )

    print(
        f"Calibration bias: "
        f"{bias * 100:+.4f} percentage points"
    )

    if bias > 0:

        print(
            "Overall tendency: "
            "Overestimation"
        )

    elif bias < 0:

        print(
            "Overall tendency: "
            "Underestimation"
        )

    else:

        print(
            "Overall mean probabilities match."
        )

    print(
        "Note: Overall agreement does not "
        "guarantee calibration across all "
        "probability ranges."
    )


# ============================================================
# PRINT CALIBRATION TABLE
# ============================================================

def print_calibration_table(
    table,
    strategy
):

    print(
        f"\n{strategy.upper()} CALIBRATION TABLE"
    )

    print("=" * 60)

    display_columns = [

        "bin",

        "lower_bound",

        "upper_bound",

        "patient_stays",

        "mortality_cases",

        "mean_predicted_probability",

        "observed_mortality_rate",

        "calibration_gap"
    ]

    print(

        table[
            display_columns
        ].round(4).to_string(
            index=False
        )
    )


# ============================================================
# SAVE CALIBRATION RESULTS
# ============================================================

def save_results(
    metadata,
    metrics,
    uniform_table,
    quantile_table,
    plot_paths
):

    uniform_path = (

        OUTPUT_DIR /

        "calibration_uniform.csv"
    )

    quantile_path = (

        OUTPUT_DIR /

        "calibration_quantile.csv"
    )

    metrics_path = (

        OUTPUT_DIR /

        "calibration_metrics.csv"
    )

    metadata_path = (

        OUTPUT_DIR /

        "calibration_metadata.json"
    )

    uniform_table.to_csv(

        uniform_path,

        index=False
    )

    quantile_table.to_csv(

        quantile_path,

        index=False
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(

        metrics_path,

        index=False
    )

    report = {

        "experiment_id":
            EXPERIMENT_ID,

        "model_name":
            MODEL_NAME,

        "generated_at":
            datetime.now(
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

        "evaluation_split":
            "validation",

        "probability_calibration":
            "uncalibrated",

        "requested_bins":
            N_BINS,

        "uniform_nonempty_bins":
            len(uniform_table),

        "quantile_nonempty_bins":
            len(quantile_table),

        "metrics":
            metrics,

        "plots": [

            str(path.name)

            for path in plot_paths
        ],

        "calibrator_fitted":
            False,

        "test_set_evaluated":
            False,

        "limitations": [

            "Calibration was assessed on "
            "development validation data.",

            "ECE and MCE depend on the "
            "selected binning strategy.",

            "Small calibration bins may "
            "produce unstable estimates.",

            "Brier skill score uses a "
            "descriptive validation prevalence "
            "reference.",

            "Multiple ICU stays may belong "
            "to the same patient.",

            "External and clinical validation "
            "have not been established."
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

    print("\nSAVED CALIBRATION RESULTS")

    print("=" * 60)

    for path in [

        uniform_path,

        quantile_path,

        metrics_path,

        metadata_path,

        *plot_paths
    ]:

        print(path)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 CALIBRATION ASSESSMENT"
    )

    print("=" * 60)

    metadata = load_experiment_metadata()

    model = load_model(metadata)

    X_val, y_val = (
        load_validation_dataset(metadata)
    )

    class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(

        X_val

    )[:, class_index]

    validate_probabilities(

        y_val,

        probabilities
    )

    uniform_table = create_calibration_table(

        y_val,

        probabilities,

        n_bins=N_BINS,

        strategy="uniform"
    )

    quantile_table = create_calibration_table(

        y_val,

        probabilities,

        n_bins=N_BINS,

        strategy="quantile"
    )

    metrics = calculate_metrics(

        y_val,

        probabilities,

        uniform_table,

        quantile_table
    )

    print_metrics(metrics)

    print_calibration_table(

        uniform_table,

        "uniform"
    )

    print_calibration_table(

        quantile_table,

        "quantile"
    )

    uniform_plot = create_calibration_plot(

        uniform_table,

        "uniform"
    )

    quantile_plot = create_calibration_plot(

        quantile_table,

        "quantile"
    )

    distribution_plot = (
        create_probability_distribution(

            y_val,

            probabilities
        )
    )

    save_results(

        metadata,

        metrics,

        uniform_table,

        quantile_table,

        [

            uniform_plot,

            quantile_plot,

            distribution_plot
        ]
    )

    print("\n" + "=" * 60)

    print(
        "CALIBRATION ASSESSMENT COMPLETED"
    )

    print("=" * 60)

    print(
        "No calibration model has been fitted."
    )

    print(
        "Existing models remain unchanged."
    )

    print(
        "Test set remains excluded "
        "from prediction evaluation."
    )


if __name__ == "__main__":

    main()
