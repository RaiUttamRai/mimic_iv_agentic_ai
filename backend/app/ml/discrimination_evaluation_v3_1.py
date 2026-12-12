
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    auc
)

from app.ml.threshold_optimization_v3_1 import (
    EXPERIMENT_ID,
    EXPERIMENT_PATH,
    calculate_file_hash
)


# ============================================================
# CONFIGURATION
# ============================================================

CALIBRATION_DIR = (
    EXPERIMENT_PATH / "probability_calibration"
)

OUTPUT_DIR = (
    EXPERIMENT_PATH / "discrimination_evaluation"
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

LABELS = {
    "uncalibrated": "Random Forest",
    "platt_scaling": "Platt Scaling",
    "isotonic_regression": "Isotonic Regression"
}


# ============================================================
# LOAD VERIFIED CALIBRATION PREDICTIONS
# ============================================================

def load_predictions():

    print("\nLOADING CALIBRATION PREDICTIONS")
    print("=" * 60)

    metadata_path = (
        CALIBRATION_DIR /
        "probability_calibration_metadata.json"
    )

    with open(
        metadata_path,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata["experiment_id"] != EXPERIMENT_ID:

        raise ValueError(
            "Experiment identifier mismatch."
        )

    if metadata["calibration_dataset"] != "validation":

        raise ValueError(
            "Expected validation predictions."
        )

    if metadata["test_set_evaluated"]:

        raise ValueError(
            "Unexpected test evaluation status."
        )

    predictions_path = (
        CALIBRATION_DIR /
        metadata["oof_predictions_filename"]
    )

    actual_hash = calculate_file_hash(
        predictions_path
    )

    expected_hash = metadata[
        "oof_predictions_sha256"
    ]

    if actual_hash != expected_hash:

        raise ValueError(
            "Prediction fingerprint mismatch."
        )

    print("Prediction fingerprint: PASSED")

    with np.load(
        predictions_path,
        allow_pickle=False
    ) as data:

        y_true = data["y_true"]

        groups = data["subject_id"]

        folds = data["fold"]

        predictions = {
            method: data[method]
            for method in METHODS
        }

    if y_true.ndim != 1:

        raise ValueError(
            "Invalid target dimensions."
        )

    if set(np.unique(y_true)) != {0, 1}:

        raise ValueError(
            "Both target classes are required."
        )

    if not (
        len(groups) == len(folds) == len(y_true)
    ):

        raise ValueError(
            "Prediction metadata length mismatch."
        )

    expected_folds = set(
        range(1, metadata["n_splits"] + 1)
    )

    if set(np.unique(folds)) != expected_folds:

        raise ValueError(
            "Invalid fold assignments."
        )

    patient_folds = pd.DataFrame({
        "subject_id": groups,
        "fold": folds
    })

    if (
        patient_folds.groupby("subject_id")["fold"]
        .nunique().max() > 1
    ):

        raise ValueError(
            "Patient appears in multiple folds."
        )

    for method, probabilities in predictions.items():

        if probabilities.shape != y_true.shape:

            raise ValueError(
                f"Invalid prediction shape: {method}"
            )

        if not np.all(np.isfinite(probabilities)):

            raise ValueError(
                f"Non-finite predictions: {method}"
            )

        if np.any(
            (probabilities < 0) |
            (probabilities > 1)
        ):

            raise ValueError(
                f"Invalid probabilities: {method}"
            )

    print("Prediction validation: PASSED")
    print("Patient fold separation: PASSED")

    print(f"ICU stays: {len(y_true):,}")

    print(
        f"Unique patients: "
        f"{len(np.unique(groups)):,}"
    )

    print(
        f"Mortality cases: "
        f"{int(y_true.sum()):,}"
    )

    print(
        f"Mortality prevalence: "
        f"{y_true.mean():.6f}"
    )

    return metadata, y_true, predictions


# ============================================================
# ROC CURVE EVALUATION
# ============================================================

def evaluate_roc(y_true, predictions):

    print("\nROC CURVE EVALUATION")
    print("=" * 60)

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    records = []

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random ranking (AUC = 0.500)"
    )

    for method, probabilities in predictions.items():

        fpr, tpr, thresholds = roc_curve(
            y_true,
            probabilities,
            drop_intermediate=False
        )

        score = float(
            roc_auc_score(
                y_true,
                probabilities
            )
        )

        records.append({
            "method": method,
            "roc_auc": score
        })

        pd.DataFrame({

            "false_positive_rate": fpr,

            "true_positive_rate": tpr,

            "threshold": thresholds

        }).to_csv(

            OUTPUT_DIR / f"roc_{method}.csv",

            index=False
        )

        ax.plot(

            fpr,

            tpr,

            linewidth=2,

            label=(
                f"{LABELS[method]} "
                f"(AUC = {score:.4f})"
            )
        )

        print(
            f"{LABELS[method]}: "
            f"{score:.8f}"
        )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")

    ax.set_title(
        "V3.1 ROC Curve Comparison\n"
        "Development Validation Dataset"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(alpha=0.25)

    ax.legend(loc="lower right")

    fig.tight_layout()

    path = OUTPUT_DIR / "roc_comparison.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return pd.DataFrame(records)


# ============================================================
# PRECISION-RECALL EVALUATION
# ============================================================

def evaluate_precision_recall(
    y_true,
    predictions
):

    print("\nPRECISION-RECALL EVALUATION")
    print("=" * 60)

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    prevalence = float(
        y_true.mean()
    )

    records = []

    ax.axhline(

        prevalence,

        linestyle="--",

        label=(
            f"Prevalence baseline "
            f"({prevalence:.4f})"
        )
    )

    for method, probabilities in predictions.items():

        precision, recall, thresholds = (
            precision_recall_curve(

                y_true,

                probabilities
            )
        )

        average_precision = float(

            average_precision_score(

                y_true,

                probabilities
            )
        )

        trapezoidal_pr_auc = float(

            auc(
                recall,
                precision
            )
        )

        records.append({

            "method": method,

            "average_precision":
                average_precision,

            "trapezoidal_pr_auc":
                trapezoidal_pr_auc,

            "prevalence_baseline":
                prevalence,

            "ap_lift_over_prevalence":
                average_precision / prevalence
        })

        pd.DataFrame({

            "precision": precision,

            "recall": recall,

            "threshold": np.append(
                thresholds,
                np.nan
            )

        }).to_csv(

            OUTPUT_DIR / f"pr_{method}.csv",

            index=False
        )

        ax.step(

            recall,

            precision,

            where="post",

            linewidth=2,

            label=(
                f"{LABELS[method]} "
                f"(AP = {average_precision:.4f})"
            )
        )

        print(
            f"{LABELS[method]}: "
            f"AP={average_precision:.8f}, "
            f"PR-AUC={trapezoidal_pr_auc:.8f}"
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "V3.1 Precision-Recall Comparison\n"
        "Development Validation Dataset"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    path = (
        OUTPUT_DIR /
        "precision_recall_comparison.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return pd.DataFrame(records)


# ============================================================
# CLASSIFICATION THRESHOLD CURVES
# ============================================================

def evaluate_threshold_curves(
    y_true,
    probabilities
):

    print("\nTHRESHOLD CURVE EVALUATION")
    print("=" * 60)

    # Regular grid for visualisation.
    # Not used for final threshold optimisation.

    thresholds = np.linspace(
        0.0,
        1.0,
        501
    )

    records = []

    for threshold in thresholds:

        predicted = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(

            y_true,

            predicted,

            labels=[0, 1]

        ).ravel()

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = tp / (tp + fn)

        specificity = tn / (tn + fp)

        f1 = (

            2 * precision * recall /
            (precision + recall)

            if precision + recall > 0

            else 0.0
        )

        f2 = (

            5 * precision * recall /
            (4 * precision + recall)

            if 4 * precision + recall > 0

            else 0.0
        )

        records.append({

            "threshold": float(threshold),

            "precision": precision,

            "recall": recall,

            "specificity": specificity,

            "f1_score": f1,

            "f2_score": f2,

            "balanced_accuracy":
                (recall + specificity) / 2,

            "accuracy":
                (tp + tn) / len(y_true),

            "true_positives": int(tp),

            "false_positives": int(fp),

            "true_negatives": int(tn),

            "false_negatives": int(fn)
        })

    table = pd.DataFrame(records)

    table.to_csv(

        OUTPUT_DIR / "threshold_curves.csv",

        index=False
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for metric in [

        "precision",

        "recall",

        "specificity",

        "f1_score",

        "f2_score",

        "balanced_accuracy"
    ]:

        ax.plot(

            table["threshold"],

            table[metric],

            linewidth=2,

            label=metric.replace(
                "_", " "
            ).title()
        )

    ax.set_xlabel(
        "Classification threshold"
    )

    ax.set_ylabel(
        "Performance score"
    )

    ax.set_title(
        "V3.1 Random Forest Threshold Performance"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    path = (
        OUTPUT_DIR /
        "threshold_performance.png"
    )

    fig.savefig(

        path,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Threshold grid points: "
        f"{len(table):,}"
    )

    print("Threshold curves: COMPLETED")

    return table


# ============================================================
# SAVE EVALUATION METADATA
# ============================================================

def save_results(
    metadata,
    y_true,
    roc_results,
    pr_results
):

    comparison = roc_results.merge(

        pr_results,

        on="method",

        validate="one_to_one"
    )

    comparison_path = (

        OUTPUT_DIR /

        "discrimination_comparison.csv"
    )

    comparison.to_csv(

        comparison_path,

        index=False
    )

    print("\nDISCRIMINATION COMPARISON")
    print("=" * 60)

    print(

        comparison.round(6).to_string(

            index=False
        )
    )

    prevalence = float(
        y_true.mean()
    )

    report = {

        "experiment_id": EXPERIMENT_ID,

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "evaluation_split":
            "validation",

        "dataset_sha256":
            metadata["dataset_sha256"],

        "split_manifest_sha256":
            metadata["split_manifest_sha256"],

        "prediction_sha256":
            metadata["oof_predictions_sha256"],

        "selected_probability_method":
            metadata["selected_method"],

        "total_stays":
            len(y_true),

        "mortality_cases":
            int(y_true.sum()),

        "mortality_prevalence":
            prevalence,

        "majority_class_accuracy":
            max(prevalence, 1 - prevalence),

        "random_ranking_roc_auc":
            0.5,

        "pr_prevalence_baseline":
            prevalence,

        "comparison":
            comparison.to_dict(
                orient="records"
            ),

        "threshold_grid_points":
            501,

        "final_threshold_selected":
            False,

        "test_set_evaluated":
            False,

        "limitations": [

            "Development validation results "
            "are not external validation.",

            "Calibrated probabilities are "
            "out-of-fold predictions.",

            "Different fitted calibrators may "
            "affect pooled probability rankings.",

            "Average precision and trapezoidal "
            "PR-AUC are different metrics.",

            "The threshold grid is for "
            "visualisation, not optimisation.",

            "The original V3 test set was "
            "previously evaluated."
        ]
    }

    metadata_path = (

        OUTPUT_DIR /

        "discrimination_metadata.json"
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

    print("\nSAVED RESULTS")
    print("=" * 60)

    print("Comparison:", comparison_path)

    print("Metadata:", metadata_path)

    print("Output directory:", OUTPUT_DIR)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    print(
        "\nMIMIC-IV V3.1 DISCRIMINATION EVALUATION"
    )

    print("=" * 60)

    metadata, y_true, predictions = (
        load_predictions()
    )

    roc_results = evaluate_roc(

        y_true,

        predictions
    )

    pr_results = evaluate_precision_recall(

        y_true,

        predictions
    )

    evaluate_threshold_curves(

        y_true,

        predictions["uncalibrated"]
    )

    save_results(

        metadata,

        y_true,

        roc_results,

        pr_results
    )

    print("\n" + "=" * 60)

    print(
        "DISCRIMINATION EVALUATION COMPLETED"
    )

    print("=" * 60)

    print(
        "Selected probability method:",
        metadata["selected_method"]
    )

    print("Existing models remain unchanged.")

    print("Final threshold remains provisional.")

    print(
        "Test set remains excluded "
        "from prediction evaluation."
    )


if __name__ == "__main__":

    main()
