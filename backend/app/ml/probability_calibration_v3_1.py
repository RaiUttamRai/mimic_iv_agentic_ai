
import json

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold

from app.ml.preprocessing_v3 import FEATURE_COLUMNS

from app.ml.threshold_optimization_v3_1 import (
    EXPERIMENT_ID,
    EXPERIMENT_PATH,
    MODEL_NAME,
    load_experiment_metadata,
    load_model,
    calculate_file_hash
)

from app.ml.train_v3_1 import (
    load_data,
    load_split_metadata,
    verify_dataset_integrity,
    load_split_manifest,
    prepare_saved_splits,
    validate_splits
)

from app.ml.calibration_assessment_v3_1 import (
    validate_probabilities,
    create_calibration_table,
    calculate_metrics
)


# ============================================================
# CONFIGURATION
# ============================================================

N_SPLITS = 5

RANDOM_STATE = 42

N_BINS = 10

SELECTION_METRIC = "log_loss"

OUTPUT_DIR = (
    EXPERIMENT_PATH /
    "probability_calibration"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

METHODS = [
    "uncalibrated",
    "platt_scaling",
    "isotonic_regression"
]


# ============================================================
# LOAD VERIFIED VALIDATION DATA
# ============================================================

def load_calibration_dataset(metadata):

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
            "Dataset fingerprint mismatch."
        )

    if (
        manifest_hash
        != metadata["split_manifest_sha256"]
    ):

        raise ValueError(
            "Split manifest fingerprint mismatch."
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
    ].copy()

    y_val = val_df[
        "mortality_target"
    ].astype(int).to_numpy()

    groups = val_df[
        "subject_id"
    ].to_numpy()

    print("\nCALIBRATION DEVELOPMENT DATA")
    print("=" * 60)

    print(f"ICU stays: {len(X_val):,}")

    print(
        f"Unique patients: "
        f"{len(np.unique(groups)):,}"
    )

    print(
        f"Mortality cases: "
        f"{int(y_val.sum()):,}"
    )

    return X_val, y_val, groups


# ============================================================
# CREATE CALIBRATORS
# ============================================================

def create_calibrator(method):

    if method == "platt_scaling":

        # Platt-style sigmoid calibration
        # using the Random Forest probability
        # as the input score.

        return LogisticRegression(

            C=1000000.0,

            solver="lbfgs",

            max_iter=2000,

            random_state=RANDOM_STATE
        )

    if method == "isotonic_regression":

        return IsotonicRegression(

            y_min=0.0,

            y_max=1.0,

            increasing=True,

            out_of_bounds="clip"
        )

    raise ValueError(
        f"Unknown calibration method: {method}"
    )


# ============================================================
# FIT CALIBRATOR
# ============================================================

def fit_calibrator(
    method,
    probabilities,
    y_true
):

    calibrator = create_calibrator(
        method
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if method == "platt_scaling":

        calibrator.fit(

            probabilities.reshape(-1, 1),

            y_true
        )

        # An increasing sigmoid should preserve
        # the original mortality score ranking.

        if calibrator.coef_[0, 0] <= 0:

            raise ValueError(
                "Non-increasing sigmoid detected."
            )

    elif method == "isotonic_regression":

        calibrator.fit(

            probabilities,

            y_true
        )

    return calibrator


# ============================================================
# GENERATE CALIBRATED PROBABILITIES
# ============================================================

def predict_calibrated(
    method,
    calibrator,
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if method == "uncalibrated":

        return probabilities.copy()

    if method == "platt_scaling":

        class_index = list(
            calibrator.classes_
        ).index(1)

        return calibrator.predict_proba(

            probabilities.reshape(-1, 1)

        )[:, class_index]

    if method == "isotonic_regression":

        return calibrator.predict(
            probabilities
        )

    raise ValueError(
        f"Unknown calibration method: {method}"
    )


# ============================================================
# PATIENT-GROUPED CROSS-VALIDATION
# ============================================================

def cross_validate_calibration(
    raw_probabilities,
    y_true,
    groups
):

    print("\nPATIENT-GROUPED CALIBRATION")
    print("=" * 60)

    splitter = StratifiedGroupKFold(

        n_splits=N_SPLITS,

        shuffle=True,

        random_state=RANDOM_STATE
    )

    oof_predictions = {

        "uncalibrated":
            raw_probabilities.copy(),

        "platt_scaling":
            np.full(len(y_true), np.nan),

        "isotonic_regression":
            np.full(len(y_true), np.nan)
    }

    evaluation_counts = np.zeros(

        len(y_true),

        dtype=int
    )

    fold_assignments = np.full(

        len(y_true),

        -1,

        dtype=int
    )

    fold_summary = []

    splits = splitter.split(

        raw_probabilities.reshape(-1, 1),

        y_true,

        groups=groups
    )

    for fold, (fit_idx, eval_idx) in enumerate(

        splits,

        start=1
    ):

        fit_groups = set(
            groups[fit_idx]
        )

        eval_groups = set(
            groups[eval_idx]
        )

        overlap = len(
            fit_groups & eval_groups
        )

        if overlap != 0:

            raise ValueError(
                f"Patient leakage in fold {fold}."
            )

        if len(np.unique(y_true[fit_idx])) != 2:

            raise ValueError(
                "Calibration fitting requires both classes."
            )

        if len(np.unique(y_true[eval_idx])) != 2:

            raise ValueError(
                "Calibration evaluation requires both classes."
            )

        print(f"\nFOLD {fold}")
        print("-" * 60)

        print(
            f"Calibration fitting stays: "
            f"{len(fit_idx):,}"
        )

        print(
            f"Calibration evaluation stays: "
            f"{len(eval_idx):,}"
        )

        print(
            f"Patient overlap: {overlap}"
        )

        print(
            f"Evaluation mortality rate: "
            f"{y_true[eval_idx].mean():.4f}"
        )

        for method in [

            "platt_scaling",

            "isotonic_regression"
        ]:

            calibrator = fit_calibrator(

                method,

                raw_probabilities[fit_idx],

                y_true[fit_idx]
            )

            calibrated = predict_calibrated(

                method,

                calibrator,

                raw_probabilities[eval_idx]
            )

            validate_probabilities(

                y_true[eval_idx],

                calibrated
            )

            oof_predictions[method][eval_idx] = (
                calibrated
            )

        evaluation_counts[eval_idx] += 1

        fold_assignments[eval_idx] = fold

        fold_summary.append({

            "fold": fold,

            "fit_stays": len(fit_idx),

            "evaluation_stays": len(eval_idx),

            "fit_patients": len(fit_groups),

            "evaluation_patients":
                len(eval_groups),

            "patient_overlap": overlap,

            "fit_mortality_cases":
                int(y_true[fit_idx].sum()),

            "evaluation_mortality_cases":
                int(y_true[eval_idx].sum())
        })

    # Every ICU stay must be evaluated once.

    if not np.all(evaluation_counts == 1):

        raise ValueError(
            "Out-of-fold coverage validation failed."
        )

    for method, probabilities in (
        oof_predictions.items()
    ):

        validate_probabilities(

            y_true,

            probabilities
        )

    print("\nOUT-OF-FOLD VALIDATION")
    print("=" * 60)

    print("Patient separation: PASSED")

    print("Prediction coverage: PASSED")

    print(
        f"Total evaluated stays: "
        f"{len(y_true):,}"
    )

    return (
        oof_predictions,
        pd.DataFrame(fold_summary),
        fold_assignments
    )


# ============================================================
# EVALUATE CALIBRATION METHODS
# ============================================================

def evaluate_methods(
    y_true,
    oof_predictions
):

    records = []

    calibration_tables = {}

    for method, probabilities in (
        oof_predictions.items()
    ):

        uniform_table = create_calibration_table(

            y_true,

            probabilities,

            n_bins=N_BINS,

            strategy="uniform"
        )

        quantile_table = create_calibration_table(

            y_true,

            probabilities,

            n_bins=N_BINS,

            strategy="quantile"
        )

        metrics = calculate_metrics(

            y_true,

            probabilities,

            uniform_table,

            quantile_table
        )

        metrics["method"] = method

        records.append(metrics)

        calibration_tables[method] = {

            "uniform": uniform_table,

            "quantile": quantile_table
        }

    comparison = pd.DataFrame(
        records
    )

    baseline = comparison.loc[

        comparison["method"] == "uncalibrated"

    ].iloc[0]

    comparison["brier_improvement"] = (

        baseline["brier_score"]

        - comparison["brier_score"]
    )

    comparison["log_loss_improvement"] = (

        baseline["log_loss"]

        - comparison["log_loss"]
    )

    return comparison, calibration_tables


# ============================================================
# SELECT CALIBRATION METHOD
# ============================================================

def select_best_method(comparison):

    ranked = comparison.sort_values(

        [SELECTION_METRIC, "brier_score"],

        ascending=[True, True]
    )

    best = ranked.iloc[0]

    selected_method = str(
        best["method"]
    )

    print("\nCALIBRATION METHOD SELECTION")
    print("=" * 60)

    print(
        "Selection metric:",
        SELECTION_METRIC
    )

    print(
        "Selected candidate:",
        selected_method
    )

    print(
        f"Brier score: "
        f"{best['brier_score']:.8f}"
    )

    print(
        f"Log loss: "
        f"{best['log_loss']:.8f}"
    )

    print(
        f"Quantile ECE: "
        f"{best['quantile_ece']:.8f}"
    )

    return selected_method


# ============================================================
# CREATE CALIBRATION COMPARISON PLOTS
# ============================================================

def create_comparison_plot(
    calibration_tables,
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

    for method, tables in (
        calibration_tables.items()
    ):

        table = tables[strategy]

        ax.plot(

            table[
                "mean_predicted_probability"
            ],

            table[
                "observed_mortality_rate"
            ],

            marker="o",

            linewidth=2,

            label=method.replace(
                "_", " "
            ).title()
        )

    ax.set_xlabel(
        "Mean predicted mortality probability"
    )

    ax.set_ylabel(
        "Observed mortality rate"
    )

    ax.set_title(

        "V3.1 Calibration Method Comparison\n"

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

    path = (

        OUTPUT_DIR /

        f"calibration_comparison_{strategy}.png"
    )

    fig.savefig(

        path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    return path


# ============================================================
# FIT FINAL CANDIDATE CALIBRATOR
# ============================================================

def fit_final_candidate(
    selected_method,
    raw_probabilities,
    y_true
):

    print("\nFINAL CANDIDATE CALIBRATOR")
    print("=" * 60)

    if selected_method == "uncalibrated":

        print(
            "Original Random Forest retained."
        )

        return None

    # Fit the selected calibration method
    # using the complete validation dataset.
    #
    # Do not evaluate this fitted calibrator
    # on the same fitting observations.

    calibrator = fit_calibrator(

        selected_method,

        raw_probabilities,

        y_true
    )

    calibrator_path = (

        OUTPUT_DIR /

        f"{selected_method}.joblib"
    )

    joblib.dump(

        calibrator,

        calibrator_path
    )

    artifact = {

        "method": selected_method,

        "filename": calibrator_path.name,

        "sha256": calculate_file_hash(
            calibrator_path
        ),

        "parameters":
            calibrator.get_params(),

        "fitting_stays": len(y_true),

        "fitting_mortality_cases":
            int(y_true.sum())
    }

    print(
        "Candidate calibrator fitted."
    )

    print(
        "Calibrator saved:",
        calibrator_path
    )

    return artifact


# ============================================================
# SAVE EXPERIMENT RESULTS
# ============================================================

def save_results(
    metadata,
    comparison,
    calibration_tables,
    fold_summary,
    fold_assignments,
    selected_method,
    calibrator_artifact,
    y_true,
    groups,
    oof_predictions,
    plot_paths
):

    comparison_path = (

        OUTPUT_DIR /

        "calibration_method_comparison.csv"
    )

    comparison.to_csv(

        comparison_path,

        index=False
    )

    fold_path = (

        OUTPUT_DIR /

        "calibration_fold_summary.csv"
    )

    fold_summary.to_csv(

        fold_path,

        index=False
    )

    for method, tables in (
        calibration_tables.items()
    ):

        for strategy, table in (
            tables.items()
        ):

            table.to_csv(

                OUTPUT_DIR /

                f"{method}_{strategy}.csv",

                index=False
            )

    # Restricted local research artifact.
    # Required for subsequent threshold selection.
    # Do not upload to public repositories.

    oof_path = (

        OUTPUT_DIR /

        "oof_calibration_predictions.npz"
    )

    np.savez_compressed(

        oof_path,

        y_true=y_true,

        subject_id=groups,

        fold=fold_assignments,

        uncalibrated=
            oof_predictions["uncalibrated"],

        platt_scaling=
            oof_predictions["platt_scaling"],

        isotonic_regression=
            oof_predictions["isotonic_regression"]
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

        "base_model_sha256":
            metadata["model_artifacts"][
                MODEL_NAME
            ]["sha256"],

        "calibration_dataset":
            "validation",

        "calibration_cv":
            "StratifiedGroupKFold",

        "n_splits":
            N_SPLITS,

        "random_state":
            RANDOM_STATE,

        "group_column":
            "subject_id",

        "calibration_methods":
            METHODS,

        "selection_metric":
            SELECTION_METRIC,

        "selected_method":
            selected_method,

        "candidate_calibrator":
            calibrator_artifact,

        "calibration_comparison":
            comparison.to_dict(
                orient="records"
            ),

        "fold_summary":
            fold_summary.to_dict(
                orient="records"
            ),

        "oof_predictions_filename":
            oof_path.name,

        "oof_predictions_sha256":
            calculate_file_hash(oof_path),

        "plots": [

            path.name

            for path in plot_paths
        ],

        "base_model_retrained":
            False,

        "test_set_evaluated":
            False,

        "final_threshold_selected":
            False,

        "clinical_deployment_validated":
            False,

        "limitations": [

            "Calibration methods were compared "
            "using patient-grouped out-of-fold "
            "development predictions.",

            "The validation data was previously "
            "used for base model selection.",

            "Selecting the best calibration method "
            "may introduce selection optimism.",

            "The final candidate calibrator was "
            "fitted using all validation observations.",

            "Out-of-fold results are not direct "
            "performance estimates of the final "
            "full-validation calibrator.",

            "The original V3 test set was "
            "previously evaluated.",

            "External clinical validation "
            "has not been performed."
        ]
    }

    metadata_path = (

        OUTPUT_DIR /

        "probability_calibration_metadata.json"
    )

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

    print("Comparison:", comparison_path)

    print("Fold summary:", fold_path)

    print("OOF predictions:", oof_path)

    print("Metadata:", metadata_path)

    for path in plot_paths:

        print("Plot:", path)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 PROBABILITY CALIBRATION"
    )

    print("=" * 60)

    metadata = load_experiment_metadata()

    model = load_model(metadata)

    X_val, y_val, groups = (
        load_calibration_dataset(metadata)
    )

    class_index = list(
        model.classes_
    ).index(1)

    raw_probabilities = model.predict_proba(

        X_val

    )[:, class_index]

    validate_probabilities(

        y_val,

        raw_probabilities
    )

    (
        oof_predictions,
        fold_summary,
        fold_assignments
    ) = cross_validate_calibration(

        raw_probabilities,

        y_val,

        groups
    )

    comparison, calibration_tables = (
        evaluate_methods(

            y_val,

            oof_predictions
        )
    )

    display_columns = [

        "method",

        "roc_auc",

        "average_precision",

        "brier_score",

        "log_loss",

        "uniform_ece",

        "quantile_ece",

        "calibration_bias"
    ]

    print("\nCALIBRATION METHOD COMPARISON")
    print("=" * 60)

    print(

        comparison[
            display_columns
        ].round(6).to_string(
            index=False
        )
    )

    print("\nCALIBRATION IMPROVEMENT")
    print("=" * 60)

    print(

        comparison[

            [
                "method",
                "brier_improvement",
                "log_loss_improvement"
            ]

        ].round(8).to_string(
            index=False
        )
    )

    selected_method = select_best_method(
        comparison
    )

    uniform_plot = create_comparison_plot(

        calibration_tables,

        "uniform"
    )

    quantile_plot = create_comparison_plot(

        calibration_tables,

        "quantile"
    )

    calibrator_artifact = fit_final_candidate(

        selected_method,

        raw_probabilities,

        y_val
    )

    save_results(

        metadata,

        comparison,

        calibration_tables,

        fold_summary,

        fold_assignments,

        selected_method,

        calibrator_artifact,

        y_val,

        groups,

        oof_predictions,

        [uniform_plot, quantile_plot]
    )

    print("\n" + "=" * 60)

    print(
        "PROBABILITY CALIBRATION COMPLETED"
    )

    print("=" * 60)

    print(
        "Selected method:",
        selected_method
    )

    print(
        "Final threshold remains provisional."
    )

    print(
        "Original Random Forest remains unchanged."
    )

    print(
        "Existing agentic system remains unchanged."
    )

    print(
        "Test set remains excluded "
        "from prediction evaluation."
    )


if __name__ == "__main__":

    main()
