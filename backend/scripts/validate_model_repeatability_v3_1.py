
import json
import hashlib
import argparse

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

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

PROBABILITY_TOLERANCE = 1e-10

METRIC_TOLERANCE = 1e-10

MODEL_NAMES = [
    "logistic_regression",
    "random_forest"
]


# ============================================================
# CALCULATE FILE FINGERPRINT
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
# FIND COMPLETED EXPERIMENTS
# ============================================================

def find_experiments():

    experiments = sorted(

        [
            path
            for path in EXPERIMENT_DIR.iterdir()

            if path.is_dir()

            and (
                path / "experiment_metadata.json"
            ).exists()
        ],

        key=lambda path: path.name
    )

    if len(experiments) < 2:

        raise ValueError(
            "At least two completed experiments "
            "are required."
        )

    return experiments


# ============================================================
# LOAD EXPERIMENT METADATA
# ============================================================

def load_metadata(experiment_path):

    metadata_path = (
        experiment_path /
        "experiment_metadata.json"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# VERIFY EXPERIMENT CONFIGURATION
# ============================================================

def validate_configuration(
    metadata_a,
    metadata_b
):

    print("\nEXPERIMENT CONFIGURATION VALIDATION")
    print("=" * 60)

    required_fields = [

        "experiment_version",
        "dataset",
        "dataset_sha256",
        "split_manifest_sha256",
        "feature_columns",
        "target_column",
        "group_column",
        "observation_window_hours",
        "random_state",
        "split_configuration",
        "model_selection_metric",
        "source_code_sha256",
        "environment"
    ]

    for field in required_fields:

        if metadata_a[field] != metadata_b[field]:

            raise ValueError(
                f"Experiment mismatch: {field}"
            )

        print(f"{field}: PASSED")

    for name in MODEL_NAMES:

        params_a = metadata_a[
            "model_artifacts"
        ][name]["parameters"]

        params_b = metadata_b[
            "model_artifacts"
        ][name]["parameters"]

        if params_a != params_b:

            raise ValueError(
                f"Hyperparameter mismatch: {name}"
            )

        print(f"{name} parameters: PASSED")

    print("\nEXPERIMENT CONFIGURATION PASSED")


# ============================================================
# LOAD VERIFIED MODEL
# ============================================================

def load_verified_model(
    experiment_path,
    metadata,
    model_name
):

    artifact = metadata[
        "model_artifacts"
    ][model_name]

    model_path = (
        experiment_path /
        artifact["filename"]
    )

    current_hash = calculate_file_hash(
        model_path
    )

    if current_hash != artifact["sha256"]:

        raise ValueError(
            f"Model fingerprint mismatch: {model_path}"
        )

    model = joblib.load(model_path)

    return model, current_hash


# ============================================================
# LOAD VALIDATION DATASET
# ============================================================

def load_validation_data(
    metadata_a,
    metadata_b
):

    df = load_data()

    split_metadata = load_split_metadata()

    dataset_hash = verify_dataset_integrity(
        df,
        split_metadata
    )

    manifest, manifest_hash = load_split_manifest(
        split_metadata
    )

    for metadata in [metadata_a, metadata_b]:

        if metadata["dataset_sha256"] != dataset_hash:

            raise ValueError(
                "Current dataset does not match experiment."
            )

        if (
            metadata["split_manifest_sha256"]
            != manifest_hash
        ):

            raise ValueError(
                "Current manifest does not match experiment."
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

    X_val = val_df[list(FEATURE_COLUMNS)]

    print(
        f"\nValidation records: {len(X_val):,}"
    )

    return X_val


# ============================================================
# COMPARE MODEL PREDICTIONS
# ============================================================

def compare_predictions(
    model_a,
    model_b,
    X_val
):

    class_index_a = list(
        model_a.classes_
    ).index(1)

    class_index_b = list(
        model_b.classes_
    ).index(1)

    probabilities_a = model_a.predict_proba(
        X_val
    )[:, class_index_a]

    probabilities_b = model_b.predict_proba(
        X_val
    )[:, class_index_b]

    differences = np.abs(
        probabilities_a - probabilities_b
    )

    max_difference = float(
        differences.max()
    )

    mean_difference = float(
        differences.mean()
    )

    exact_matches = int(
        np.sum(
            probabilities_a == probabilities_b
        )
    )

    matching_within_tolerance = int(
        np.sum(
            differences <= PROBABILITY_TOLERANCE
        )
    )

    repeatability_passed = bool(
        np.allclose(
            probabilities_a,
            probabilities_b,
            atol=PROBABILITY_TOLERANCE,
            rtol=0
        )
    )

    return {

        "total_predictions":
            len(probabilities_a),

        "exact_matches":
            exact_matches,

        "matching_within_tolerance":
            matching_within_tolerance,

        "maximum_probability_difference":
            max_difference,

        "mean_probability_difference":
            mean_difference,

        "probability_tolerance":
            PROBABILITY_TOLERANCE,

        "prediction_repeatability_passed":
            repeatability_passed
    }


# ============================================================
# COMPARE VALIDATION METRICS
# ============================================================

def compare_metrics(
    metadata_a,
    metadata_b,
    model_name
):

    metrics_a = metadata_a[
        "model_artifacts"
    ][model_name]["validation_metrics"]

    metrics_b = metadata_b[
        "model_artifacts"
    ][model_name]["validation_metrics"]

    results = {}

    for metric in [
        "roc_auc",
        "average_precision",
        "brier_score"
    ]:

        value_a = float(metrics_a[metric])

        value_b = float(metrics_b[metric])

        difference = abs(
            value_a - value_b
        )

        results[metric] = {

            "experiment_a": value_a,

            "experiment_b": value_b,

            "absolute_difference": difference,

            "passed":
                difference <= METRIC_TOLERANCE
        }

    return results


# ============================================================
# VALIDATE INDIVIDUAL MODEL
# ============================================================

def validate_model(
    model_name,
    experiment_a,
    experiment_b,
    metadata_a,
    metadata_b,
    X_val
):

    print(f"\nMODEL: {model_name}")
    print("=" * 60)

    model_a, hash_a = load_verified_model(
        experiment_a,
        metadata_a,
        model_name
    )

    model_b, hash_b = load_verified_model(
        experiment_b,
        metadata_b,
        model_name
    )

    prediction_results = compare_predictions(
        model_a,
        model_b,
        X_val
    )

    metric_results = compare_metrics(
        metadata_a,
        metadata_b,
        model_name
    )

    metrics_passed = all(

        result["passed"]

        for result in metric_results.values()
    )

    model_passed = (

        prediction_results[
            "prediction_repeatability_passed"
        ]

        and metrics_passed
    )

    print(
        "Model file integrity: PASSED"
    )

    print(
        "Identical model file fingerprints:",
        hash_a == hash_b
    )

    print(
        "Total predictions:",
        prediction_results["total_predictions"]
    )

    print(
        "Exact probability matches:",
        prediction_results["exact_matches"]
    )

    print(
        "Matches within tolerance:",
        prediction_results[
            "matching_within_tolerance"
        ]
    )

    print(
        "Maximum probability difference:",
        prediction_results[
            "maximum_probability_difference"
        ]
    )

    print(
        "Mean probability difference:",
        prediction_results[
            "mean_probability_difference"
        ]
    )

    print("\nVALIDATION METRIC COMPARISON")

    for metric, result in metric_results.items():

        print(
            f"{metric}: "
            f"{result['experiment_a']:.12f} vs "
            f"{result['experiment_b']:.12f} "
            f"| Difference: "
            f"{result['absolute_difference']:.12f}"
        )

    print(
        "\nPrediction repeatability:",
        "PASSED" if model_passed else "FAILED"
    )

    return {

        "model_name": model_name,

        "model_a_sha256": hash_a,

        "model_b_sha256": hash_b,

        "identical_model_files":
            hash_a == hash_b,

        "prediction_comparison":
            prediction_results,

        "metric_comparison":
            metric_results,

        "metrics_passed":
            metrics_passed,

        "model_repeatability_passed":
            model_passed
    }


# ============================================================
# SAVE REPEATABILITY REPORT
# ============================================================

def save_report(
    metadata_a,
    metadata_b,
    results,
    all_passed
):

    output_dir = (
        EXPERIMENT_DIR /
        "repeatability_reports"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    report_path = (
        output_dir /
        f"repeatability_{timestamp}.json"
    )

    report = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "experiment_a":
            metadata_a["experiment_id"],

        "experiment_b":
            metadata_b["experiment_id"],

        "dataset_sha256":
            metadata_a["dataset_sha256"],

        "split_manifest_sha256":
            metadata_a["split_manifest_sha256"],

        "evaluation_split":
            "validation",

        "configuration_validation_passed":
            True,

        "test_set_evaluated":
            False,

        "model_results":
            results,

        "all_repeatability_checks_passed":
            all_passed,

        "limitations": [

            "Repeatability was assessed on "
            "the validation dataset.",

            "Results apply to the recorded "
            "software environment.",

            "Identical predictions do not require "
            "identical serialized model files.",

            "Clinical deployment and external "
            "generalisation were not assessed."
        ]
    }

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print(
        "\nRepeatability report saved:",
        report_path
    )


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment-a",
        default=None
    )

    parser.add_argument(
        "--experiment-b",
        default=None
    )

    args = parser.parse_args()

    print("\nV3.1 MODEL REPEATABILITY VALIDATION")
    print("=" * 60)

    experiments = find_experiments()

    experiment_a = (

        EXPERIMENT_DIR / args.experiment_a

        if args.experiment_a

        else experiments[-2]
    )

    experiment_b = (

        EXPERIMENT_DIR / args.experiment_b

        if args.experiment_b

        else experiments[-1]
    )

    if experiment_a.resolve() == experiment_b.resolve():

        raise ValueError(
            "Select two different experiments."
        )

    print(
        "Experiment A:",
        experiment_a.name
    )

    print(
        "Experiment B:",
        experiment_b.name
    )

    metadata_a = load_metadata(
        experiment_a
    )

    metadata_b = load_metadata(
        experiment_b
    )

    validate_configuration(
        metadata_a,
        metadata_b
    )

    X_val = load_validation_data(
        metadata_a,
        metadata_b
    )

    results = {}

    for model_name in MODEL_NAMES:

        results[model_name] = validate_model(

            model_name,

            experiment_a,

            experiment_b,

            metadata_a,

            metadata_b,

            X_val
        )

    all_passed = all(

        result["model_repeatability_passed"]

        for result in results.values()
    )

    save_report(
        metadata_a,
        metadata_b,
        results,
        all_passed
    )

    print("\n" + "=" * 60)

    if all_passed:

        print(
            "ALL MODEL REPEATABILITY "
            "VALIDATIONS PASSED"
        )

    else:

        raise RuntimeError(
            "Model repeatability validation failed."
        )

    print("=" * 60)

    print(
        "Test dataset remains excluded "
        "from prediction evaluation."
    )


if __name__ == "__main__":

    main()
