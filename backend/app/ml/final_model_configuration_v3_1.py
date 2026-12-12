
"""
MIMIC-IV V3.1
Phase 9.4.8 - Final Model Configuration

Purpose:
    Consolidate verified research artifacts into a single
    authoritative model configuration.

Constraints:
    - No model retraining
    - No threshold modification
    - No probability recalibration
    - No new predictions
    - No database access
    - No modification of the existing agentic system
"""

import csv
import hashlib
import json
import math

from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[3]

EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"

EXPERIMENT_PATH = (
    PROJECT_DIR
    / "models"
    / "experiments"
    / "v3_1"
    / EXPERIMENT_ID
)

THRESHOLD_PATH = (
    EXPERIMENT_PATH / "final_threshold_selection"
)

TEST_PATH = (
    EXPERIMENT_PATH / "final_test_evaluation"
)

BOOTSTRAP_PATH = (
    EXPERIMENT_PATH / "bootstrap_evaluation"
)

CALIBRATION_PATH = (
    EXPERIMENT_PATH / "probability_calibration"
)

OUTPUT_PATH = (
    EXPERIMENT_PATH / "final_model_configuration"
)

EXPECTED_THRESHOLD = 0.10802850450870666

EXPECTED_MODEL_HASH = (
    "6ca317bcf32e00392b15771836b11ab757"
    "36307399a629f195f72d24362b56fb"
)

EXPECTED_FEATURES = [
    "heart_rate_mean",
    "heart_rate_min",
    "heart_rate_max",
    "resp_rate_mean",
    "spo2_mean",
    "map_mean",
    "lactate_mean",
    "creatinine_mean",
    "hemoglobin_mean",
    "platelets_mean",
    "wbc_mean",
]

EXPECTED_TEST_METRICS = {
    "accuracy": 0.70159189580318382,
    "precision": 0.21597044614947428,
    "recall": 0.69469835466179164,
    "specificity": 0.70240535001617943,
    "f1_score": 0.32950357684803816,
    "f2_score": 0.4813172894236859,
    "balanced_accuracy": 0.69855185233898553,
    "roc_auc": 0.7656246395110304,
    "average_precision": 0.33998107749239015,
    "brier_score": 0.08252402857534875,
    "log_loss": 0.2886411842981381,
}


# ============================================================
# 2. GENERAL UTILITY FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + title)
    print("=" * 70)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def calculate_file_hash(file_path):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_json(file_path):
    file_path = Path(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(file_path):
    with Path(file_path).open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def save_json(file_path, data):
    with Path(file_path).open(
        "x",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def relative_path(file_path):
    return Path(file_path).resolve().relative_to(
        PROJECT_DIR.resolve()
    ).as_posix()


def safe_child(directory, filename):
    directory = Path(directory).resolve()
    path = (directory / filename).resolve()

    require(
        path.is_relative_to(directory),
        f"Unsafe artifact path: {filename}"
    )

    return path


def assert_close(actual, expected, name, tolerance=1e-8):
    actual = float(actual)
    expected = float(expected)

    require(
        math.isfinite(actual)
        and math.isfinite(expected),
        f"Non-finite value: {name}"
    )

    require(
        math.isclose(
            actual,
            expected,
            rel_tol=0,
            abs_tol=tolerance
        ),
        (
            f"{name} mismatch: "
            f"actual={actual}, expected={expected}"
        )
    )


# ============================================================
# 3. METADATA FINGERPRINT VERIFICATION
# ============================================================

def verify_metadata(directory, metadata_filename):

    metadata_file = directory / metadata_filename

    fingerprint_file = metadata_file.with_suffix(
        ".sha256"
    )

    expected_hash = fingerprint_file.read_text(
        encoding="utf-8"
    ).strip().lower()

    actual_hash = calculate_file_hash(metadata_file)

    require(
        actual_hash == expected_hash,
        f"Metadata fingerprint mismatch: {metadata_file}"
    )

    metadata = load_json(metadata_file)

    if "experiment_id" in metadata:
        require(
            metadata["experiment_id"] == EXPERIMENT_ID,
            f"Experiment mismatch: {metadata_filename}"
        )

    print(f"{metadata_filename}: PASSED")

    return metadata, actual_hash


# ============================================================
# 4. SOURCE ARTIFACT VERIFICATION
# ============================================================

def verify_artifacts(directory, metadata):

    artifact_hashes = metadata.get("artifact_sha256")

    require(
        isinstance(artifact_hashes, dict)
        and len(artifact_hashes) > 0,
        f"No artifact fingerprints found in {directory}"
    )

    verified = {}

    for filename, expected_hash in artifact_hashes.items():

        file_path = safe_child(directory, filename)

        actual_hash = calculate_file_hash(file_path)

        require(
            actual_hash == str(expected_hash).lower(),
            f"Artifact fingerprint mismatch: {filename}"
        )

        verified[filename] = actual_hash

        print(f"{filename}: PASSED")

    print(f"Verified artifacts: {len(verified)}")

    return verified


# ============================================================
# 5. LOCKED THRESHOLD CONFIGURATION
# ============================================================

def validate_threshold_configuration():

    print_section("LOCKED THRESHOLD CONFIGURATION")

    config, config_hash = verify_metadata(
        THRESHOLD_PATH,
        "final_threshold_config.json"
    )

    require(
        config["experiment_id"] == EXPERIMENT_ID,
        "Incorrect experiment ID"
    )

    require(
        config["configuration_status"] == "locked",
        "Threshold configuration is not locked"
    )

    model_config = config["model"]
    threshold_config = config["threshold"]

    require(
        model_config["name"] == "random_forest",
        "Unexpected selected model"
    )

    require(
        model_config["probability_method"] == "uncalibrated",
        "Unexpected probability method"
    )

    require(
        model_config["positive_class"] == 1,
        "Unexpected positive class"
    )

    require(
        model_config["feature_columns"] == EXPECTED_FEATURES,
        "Feature names or feature order mismatch"
    )

    require(
        model_config["observation_window_hours"] == 24,
        "Observation window mismatch"
    )

    require(
        threshold_config["strategy"] == "maximum_f2",
        "Incorrect threshold strategy"
    )

    require(
        threshold_config["selection_dataset"] == "validation",
        "Threshold was not selected on validation data"
    )

    require(
        threshold_config["classification_rule"]
        == "probability >= threshold",
        "Classification rule mismatch"
    )

    require(
        float(threshold_config["value"]) == EXPECTED_THRESHOLD,
        "Locked threshold has changed"
    )

    print("Model selection: PASSED")
    print("Feature configuration: PASSED")
    print("Observation window: PASSED")
    print("Threshold strategy: maximum_f2")
    print(f"Locked threshold: {EXPECTED_THRESHOLD}")
    print("Threshold consistency: PASSED")

    return config, config_hash


# ============================================================
# 6. TRAINED MODEL INTEGRITY
# ============================================================

def validate_model(threshold_config):

    print_section("TRAINED MODEL INTEGRITY")

    model_config = threshold_config["model"]

    model_path = safe_child(
        EXPERIMENT_PATH,
        model_config["filename"]
    )

    actual_hash = calculate_file_hash(model_path)

    require(
        actual_hash == model_config["sha256"],
        "Model does not match locked configuration"
    )

    require(
        actual_hash == EXPECTED_MODEL_HASH,
        "Model does not match the previously verified model"
    )

    print(f"Model: {model_path.name}")
    print(f"Model SHA256: {actual_hash}")
    print("Model fingerprint: PASSED")
    print("Model loaded into memory: NO")

    return model_path, actual_hash


# ============================================================
# 7. CALIBRATION SELECTION
# ============================================================

def validate_calibration(threshold_config):

    print_section("CALIBRATION SELECTION")

    metadata_path = (
        CALIBRATION_PATH
        / "probability_calibration_metadata.json"
    )

    metadata = load_json(metadata_path)

    require(
        metadata["experiment_id"] == EXPERIMENT_ID,
        "Calibration experiment mismatch"
    )

    require(
        metadata["selected_method"] == "uncalibrated",
        "Calibration method has changed"
    )

    require(
        metadata["calibration_dataset"] == "validation",
        "Incorrect calibration dataset"
    )

    require(
        metadata["test_set_evaluated"] is False,
        "Test data was used during calibration"
    )

    dataset = threshold_config["dataset"]

    require(
        metadata["dataset_sha256"] == dataset["sha256"],
        "Calibration dataset fingerprint mismatch"
    )

    require(
        metadata["split_manifest_sha256"]
        == dataset["split_manifest_sha256"],
        "Calibration split fingerprint mismatch"
    )

    predictions_path = safe_child(
        CALIBRATION_PATH,
        metadata["oof_predictions_filename"]
    )

    predictions_hash = calculate_file_hash(
        predictions_path
    )

    require(
        predictions_hash
        == metadata["oof_predictions_sha256"],
        "Calibration prediction fingerprint mismatch"
    )

    print("Selected method: uncalibrated")
    print("Validation-only calibration: PASSED")
    print("Dataset consistency: PASSED")
    print("Calibration prediction fingerprint: PASSED")

    return metadata


# ============================================================
# 8. FINAL TEST EVALUATION VERIFICATION
# ============================================================

def validate_test_evaluation():

    print_section("FINAL TEST EVALUATION")

    metadata, metadata_hash = verify_metadata(
        TEST_PATH,
        "final_test_evaluation_metadata.json"
    )

    require(
        metadata["evaluation_status"] == "completed",
        "Final test evaluation is incomplete"
    )

    constraints = metadata["evaluation_constraints"]

    expected_constraints = {
        "model_retrained": False,
        "threshold_changed": False,
        "probability_recalibrated": False,
        "test_set_evaluated": True,
        "existing_agentic_system_modified": False,
    }

    for key, expected in expected_constraints.items():

        require(
            constraints.get(key) is expected,
            f"Test evaluation constraint failed: {key}"
        )

    artifacts = verify_artifacts(TEST_PATH, metadata)

    require(
        len(artifacts) == 16,
        "Unexpected number of final test artifacts"
    )

    classification = metadata["classification_metrics"]
    probability = metadata["probability_metrics"]

    all_metrics = {
        **classification,
        **probability
    }

    for metric, expected in EXPECTED_TEST_METRICS.items():

        assert_close(
            all_metrics[metric],
            expected,
            metric
        )

        print(f"{metric}: PASSED")

    print("Final test evaluation: PASSED")

    return metadata, metadata_hash, artifacts


# ============================================================
# 9. BOOTSTRAP EVALUATION VERIFICATION
# ============================================================

def validate_bootstrap_evaluation(test_metadata):

    print_section("BOOTSTRAP EVALUATION")

    metadata, metadata_hash = verify_metadata(
        BOOTSTRAP_PATH,
        "bootstrap_metadata.json"
    )

    artifacts = verify_artifacts(
        BOOTSTRAP_PATH,
        metadata
    )

    constraints = metadata.get(
        "evaluation_constraints",
        {}
    )

    required_constraints = [
        "model_loaded",
        "model_retrained",
        "new_predictions_generated",
        "threshold_changed",
        "probability_recalibrated",
        "database_accessed",
    ]

    for key in required_constraints:

        require(
            constraints.get(key) is False,
            f"Bootstrap constraint failed: {key}"
        )

    print("Bootstrap evaluation constraints: PASSED")

    # Load verified bootstrap confidence intervals.
    ci_filename = "bootstrap_confidence_intervals.csv"

    require(
        ci_filename in artifacts,
        "Confidence interval CSV is not fingerprinted"
    )

    ci_rows = load_csv(
        BOOTSTRAP_PATH / ci_filename
    )

    require(
        len(ci_rows) == 26,
        "Unexpected number of confidence interval metrics"
    )

    confidence_intervals = {}

    for row in ci_rows:

        metric = row["metric"]

        require(
            metric not in confidence_intervals,
            f"Duplicate bootstrap metric: {metric}"
        )

        point = float(row["point_estimate"])
        lower = float(row["ci_lower"])
        upper = float(row["ci_upper"])
        standard_error = float(
            row["bootstrap_standard_error"]
        )

        require(
            all(
                math.isfinite(value)
                for value in [
                    point,
                    lower,
                    upper,
                    standard_error
                ]
            ),
            f"Invalid bootstrap values: {metric}"
        )

        require(
            lower <= upper,
            f"Invalid confidence interval: {metric}"
        )

        require(
            standard_error >= 0,
            f"Invalid standard error: {metric}"
        )

        confidence_intervals[metric] = {
            "point_estimate": point,
            "standard_error": standard_error,
            "ci_lower": lower,
            "ci_upper": upper,
            "confidence_level": 0.95,
        }

    # Verify bootstrap point estimates against frozen
    # final test metrics.

    test_metrics = {
        **test_metadata["classification_metrics"],
        **test_metadata["probability_metrics"],
        **test_metadata["calibration_metrics"],
        "brier_skill_score": test_metadata[
            "baseline_comparison"
        ]["brier_skill_score"],
    }

    verified_count = 0

    for metric, interval in confidence_intervals.items():

        require(
            metric in test_metrics,
            f"Bootstrap metric missing from test metadata: {metric}"
        )

        assert_close(
            interval["point_estimate"],
            test_metrics[metric],
            f"Bootstrap {metric}",
            tolerance=1e-6
        )

        verified_count += 1

        print(f"{metric}: PASSED")

    require(
        verified_count == 26,
        "Not all bootstrap metrics were verified"
    )

    # Verify the saved number of bootstrap iterations.

    distribution_filename = "bootstrap_distributions.csv"

    require(
        distribution_filename in artifacts,
        "Bootstrap distribution CSV is not fingerprinted"
    )

    distributions = load_csv(
        BOOTSTRAP_PATH / distribution_filename
    )

    require(
        len(distributions) == 2000,
        "Expected 2,000 valid bootstrap iterations"
    )

    invalid_filename = "invalid_bootstrap_iterations.csv"

    require(
        invalid_filename in artifacts,
        "Invalid iteration CSV is not fingerprinted"
    )

    invalid_iterations = load_csv(
        BOOTSTRAP_PATH / invalid_filename
    )

    require(
        len(invalid_iterations) == 0,
        "Invalid bootstrap iterations were found"
    )

    print("Bootstrap point estimates: PASSED")
    print("Confidence interval validation: PASSED")
    print(f"Valid iterations: {len(distributions):,}")
    print(f"Invalid iterations: {len(invalid_iterations)}")

    return (
        metadata,
        metadata_hash,
        artifacts,
        confidence_intervals
    )


# ============================================================
# 10. SOURCE PROVENANCE
# ============================================================

def build_source_provenance():

    source_files = [
        EXPERIMENT_PATH / "experiment_metadata.json",

        THRESHOLD_PATH / "final_threshold_config.json",
        THRESHOLD_PATH / "final_threshold_config.sha256",

        CALIBRATION_PATH
        / "probability_calibration_metadata.json",

        TEST_PATH / "final_test_evaluation_metadata.json",
        TEST_PATH / "final_test_evaluation_metadata.sha256",

        BOOTSTRAP_PATH / "bootstrap_metadata.json",
        BOOTSTRAP_PATH / "bootstrap_metadata.sha256",

        BOOTSTRAP_PATH / "bootstrap_confidence_intervals.csv",
    ]

    provenance = {}

    for file_path in source_files:

        provenance[relative_path(file_path)] = (
            calculate_file_hash(file_path)
        )

    return provenance


# ============================================================
# 11. BUILD FINAL MODEL CONFIGURATION
# ============================================================

def build_final_configuration(
    threshold_config,
    model_path,
    model_hash,
    calibration_metadata,
    test_metadata,
    bootstrap_metadata,
    confidence_intervals,
    test_artifacts,
    bootstrap_artifacts,
    provenance
):

    print_section("BUILDING FINAL MODEL CONFIGURATION")

    experiment_metadata = load_json(
        EXPERIMENT_PATH / "experiment_metadata.json"
    )

    dataset_config = threshold_config["dataset"]

    # Verify experiment and threshold dataset fingerprints.

    require(
        experiment_metadata["dataset_sha256"]
        == dataset_config["sha256"],
        "Experiment dataset fingerprint mismatch"
    )

    require(
        experiment_metadata["split_manifest_sha256"]
        == dataset_config["split_manifest_sha256"],
        "Experiment split fingerprint mismatch"
    )

    configuration = {

        "configuration_version": "1.0.0",

        "model_version": "v3_1_random_forest",

        "experiment_id": EXPERIMENT_ID,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration_status": "locked",

        # ----------------------------------------------------
        # Intended use
        # ----------------------------------------------------

        "intended_use": {
            "purpose": "Academic mortality prediction research",
            "research_only": True,
            "clinical_validation_completed": False,
            "clinical_deployment_approved": False,
            "external_validation_completed": False,
            "robustness_validation_completed": False,
            "agentic_integration_completed": False,
        },

        # ----------------------------------------------------
        # Model information
        # ----------------------------------------------------

        "model": {
            "algorithm": "RandomForestClassifier",
            "name": "random_forest",
            "path": relative_path(model_path),
            "sha256": model_hash,
            "positive_class": 1,
            "negative_class": 0,
            "probability_method": "uncalibrated",
            "parameters": {
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 10,
                "random_state": 42,
            },
        },

        # ----------------------------------------------------
        # Prediction configuration
        # ----------------------------------------------------

        "prediction": {
            "target": "In-hospital mortality",
            "target_column": "mortality_target",
            "prediction_unit": "ICU stay",
            "patient_group_column": "subject_id",
            "observation_window_hours": 24,
            "prediction_time": "ICU admission plus 24 hours",
            "threshold": float(
                threshold_config["threshold"]["value"]
            ),
            "threshold_strategy": "maximum_f2",
            "threshold_selection_dataset": "validation",
            "classification_rule": "probability >= threshold",
            "threshold_locked": True,
            "beta": 2.0,
            "class_labels": {
                "0": "Predicted survival",
                "1": "Predicted mortality",
            },
        },

        # ----------------------------------------------------
        # Feature configuration
        # ----------------------------------------------------

        "features": {
            "original_feature_count": len(EXPECTED_FEATURES),
            "columns": EXPECTED_FEATURES,
            "feature_order_required": True,
            "observation_window_hours": 24,
            "aggregation_required": True,
            "preprocessing_source": "Saved fitted model pipeline",
            "definitions": {
                "heart_rate_mean": {
                    "description": "Mean heart rate",
                    "unit": "beats/min",
                },
                "heart_rate_min": {
                    "description": "Minimum heart rate",
                    "unit": "beats/min",
                },
                "heart_rate_max": {
                    "description": "Maximum heart rate",
                    "unit": "beats/min",
                },
                "resp_rate_mean": {
                    "description": "Mean respiratory rate",
                    "unit": "breaths/min",
                },
                "spo2_mean": {
                    "description": "Mean oxygen saturation",
                    "unit": "%",
                },
                "map_mean": {
                    "description": "Mean arterial pressure",
                    "unit": "mmHg",
                },
                "lactate_mean": {
                    "description": "Mean lactate",
                    "unit": "mmol/L",
                },
                "creatinine_mean": {
                    "description": "Mean creatinine",
                    "unit": "mg/dL",
                },
                "hemoglobin_mean": {
                    "description": "Mean hemoglobin",
                    "unit": "g/dL",
                },
                "platelets_mean": {
                    "description": "Mean platelet count",
                    "unit": "K/uL",
                },
                "wbc_mean": {
                    "description": "Mean white blood cell count",
                    "unit": "K/uL",
                },
            },
            "units_require_source_verification": True,
        },

        # ----------------------------------------------------
        # Dataset provenance
        # ----------------------------------------------------

        "dataset": {
            "name": dataset_config["name"],
            "sha256": dataset_config["sha256"],
            "split_manifest_sha256": dataset_config[
                "split_manifest_sha256"
            ],
            "total_icu_stays": 68320,
            "total_unique_patients": 54375,
            "split_method": "Patient-grouped split",
            "training": {
                "icu_stays": 47769,
                "unique_patients": 38061,
                "mortality_cases": 5230,
            },
            "validation": {
                "icu_stays": 10186,
                "unique_patients": 8157,
                "mortality_cases": 1091,
            },
            "testing": {
                "icu_stays": 10365,
                "unique_patients": 8157,
                "mortality_cases": 1094,
                "survival_cases": 9271,
            },
        },

        # ----------------------------------------------------
        # Probability calibration
        # ----------------------------------------------------

        "calibration": {
            "selected_method": calibration_metadata[
                "selected_method"
            ],
            "selection_dataset": "validation",
            "selection_metric": "log_loss",
            "methods_evaluated": [
                "uncalibrated",
                "platt_scaling",
                "isotonic_regression",
            ],
            "additional_calibrator_required": False,
            "test_calibration_metrics": test_metadata[
                "calibration_metrics"
            ],
        },

        # ----------------------------------------------------
        # Validation performance
        # ----------------------------------------------------

        "validation_performance": {
            "classification_metrics": threshold_config[
                "validation_classification_metrics"
            ],
            "probability_metrics": threshold_config[
                "validation_probability_metrics"
            ],
        },

        # ----------------------------------------------------
        # Final test performance
        # ----------------------------------------------------

        "test_performance": {
            "evaluation_type": "Retrospective internal validation",
            "classification_metrics": test_metadata[
                "classification_metrics"
            ],
            "probability_metrics": test_metadata[
                "probability_metrics"
            ],
            "baseline_comparison": test_metadata[
                "baseline_comparison"
            ],
            "confusion_matrix": {
                "true_negatives": 6512,
                "false_positives": 2759,
                "false_negatives": 334,
                "true_positives": 760,
            },
        },

        # ----------------------------------------------------
        # Statistical uncertainty
        # ----------------------------------------------------

        "bootstrap": {
            "method": "Patient-clustered bootstrap",
            "sampling_unit": "subject_id",
            "evaluation_unit": "ICU stay",
            "sampling_with_replacement": True,
            "requested_iterations": 2000,
            "valid_iterations": 2000,
            "invalid_iterations": 0,
            "patients_per_iteration": 8157,
            "confidence_level": 0.95,
            "random_seed": 42,
            "confidence_intervals": confidence_intervals,
            "conditional_on_fixed_model": True,
        },

        # ----------------------------------------------------
        # Explainability
        # ----------------------------------------------------

        "explainability": {
            "planned_method": "SHAP TreeExplainer",
            "explained_class": 1,
            "group_missing_indicators": True,
            "causal_interpretation_allowed": False,
            "v3_1_integration_verified": False,
        },

        # ----------------------------------------------------
        # Source artifacts
        # ----------------------------------------------------

        "source_artifacts": {
            "metadata_sha256": provenance,
            "test_artifact_sha256": test_artifacts,
            "bootstrap_artifact_sha256": bootstrap_artifacts,
        },

        # ----------------------------------------------------
        # Configuration verification
        # ----------------------------------------------------

        "verification": {
            "model_fingerprint_passed": True,
            "threshold_fingerprint_passed": True,
            "locked_threshold_verified": True,
            "calibration_selection_verified": True,
            "dataset_fingerprint_consistency_passed": True,
            "split_fingerprint_consistency_passed": True,
            "test_metadata_fingerprint_passed": True,
            "test_artifacts_verified": True,
            "bootstrap_metadata_fingerprint_passed": True,
            "bootstrap_artifacts_verified": True,
            "bootstrap_point_estimates_verified": True,
            "confidence_intervals_verified": True,
        },

        # ----------------------------------------------------
        # Execution constraints
        # ----------------------------------------------------

        "execution_constraints": {
            "model_loaded": False,
            "model_retrained": False,
            "threshold_changed": False,
            "probability_recalibrated": False,
            "new_predictions_generated": False,
            "database_accessed": False,
            "existing_agentic_system_modified": False,
        },

        # ----------------------------------------------------
        # Research limitations
        # ----------------------------------------------------

        "limitations": [
            "Retrospective internal validation only.",
            "External validation has not been performed.",
            "The original V3 test population was previously examined.",
            "The V3.1 test evaluation is not an independent external test.",
            "Low precision results in substantial false positives.",
            "The model misses a proportion of mortality cases.",
            "Maximum F2 is a statistical threshold selection strategy, not a clinically validated decision rule.",
            "Bootstrap intervals exclude model training and threshold selection uncertainty.",
            "Calibration errors may differ across patient subgroups.",
            "High predicted probability bins contain relatively few observations.",
            "Robustness and subgroup evaluation remain pending.",
            "SHAP explanations describe model behaviour rather than causality.",
            "Feature units require verification against source measurement units.",
            "Not suitable for autonomous clinical decision-making.",
        ],

        "disclaimer": (
            "This model is an academic research prototype. "
            "It is not a clinically validated medical device "
            "and must not be used for diagnosis, treatment, "
            "triage or autonomous clinical decision-making."
        ),
    }

    print("Final configuration constructed: PASSED")

    return configuration


# ============================================================
# 12. FINAL CONFIGURATION VALIDATION
# ============================================================

def validate_final_configuration(config):

    print_section("FINAL CONFIGURATION VALIDATION")

    require(
        config["configuration_status"] == "locked",
        "Configuration must remain locked"
    )

    require(
        config["prediction"]["threshold"]
        == EXPECTED_THRESHOLD,
        "Final threshold mismatch"
    )

    require(
        config["model"]["sha256"] == EXPECTED_MODEL_HASH,
        "Final model fingerprint mismatch"
    )

    require(
        config["features"]["columns"] == EXPECTED_FEATURES,
        "Final feature configuration mismatch"
    )

    dataset = config["dataset"]

    splits = [
        dataset["training"],
        dataset["validation"],
        dataset["testing"],
    ]

    require(
        sum(split["icu_stays"] for split in splits)
        == dataset["total_icu_stays"],
        "Dataset stay totals do not match"
    )

    require(
        sum(split["unique_patients"] for split in splits)
        == dataset["total_unique_patients"],
        "Dataset patient totals do not match"
    )

    matrix = config["test_performance"]["confusion_matrix"]

    tn = matrix["true_negatives"]
    fp = matrix["false_positives"]
    fn = matrix["false_negatives"]
    tp = matrix["true_positives"]

    require(
        tn + fp + fn + tp == dataset["testing"]["icu_stays"],
        "Confusion matrix total mismatch"
    )

    require(
        tp + fn == dataset["testing"]["mortality_cases"],
        "Mortality count mismatch"
    )

    require(
        tn + fp == dataset["testing"]["survival_cases"],
        "Survival count mismatch"
    )

    classification = config[
        "test_performance"
    ]["classification_metrics"]

    assert_close(
        (tp + tn) / (tn + fp + fn + tp),
        classification["accuracy"],
        "Accuracy"
    )

    assert_close(
        tp / (tp + fp),
        classification["precision"],
        "Precision"
    )

    assert_close(
        tp / (tp + fn),
        classification["recall"],
        "Recall"
    )

    assert_close(
        tn / (tn + fp),
        classification["specificity"],
        "Specificity"
    )

    assert_close(
        (5 * tp) / (5 * tp + 4 * fn + fp),
        classification["f2_score"],
        "F2 score"
    )

    require(
        config["intended_use"]["research_only"] is True,
        "Research-only restriction missing"
    )

    require(
        config["intended_use"][
            "clinical_deployment_approved"
        ] is False,
        "Invalid clinical deployment status"
    )

    require(
        all(config["verification"].values()),
        "Configuration verification incomplete"
    )

    require(
        not any(config["execution_constraints"].values()),
        "Execution constraints violated"
    )

    print("Model configuration: PASSED")
    print("Dataset consistency: PASSED")
    print("Confusion matrix consistency: PASSED")
    print("Performance consistency: PASSED")
    print("Research restrictions: PASSED")


# ============================================================
# 13. GENERATE MODEL SUMMARY CSV
# ============================================================

def save_model_summary(file_path, config):

    intervals = config["bootstrap"]["confidence_intervals"]

    primary_metrics = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "f2_score",
        "balanced_accuracy",
        "negative_predictive_value",
        "brier_score",
        "log_loss",
        "uniform_ece",
        "quantile_ece",
        "calibration_bias",
        "brier_skill_score",
    ]

    with file_path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "metric",
                "point_estimate",
                "standard_error",
                "ci_lower",
                "ci_upper",
                "confidence_level",
            ]
        )

        writer.writeheader()

        for metric in primary_metrics:

            writer.writerow({
                "metric": metric,
                **intervals[metric]
            })


# ============================================================
# 14. GENERATE RESEARCH MODEL CARD
# ============================================================

def save_model_card(file_path, config):

    intervals = config["bootstrap"]["confidence_intervals"]

    lines = [
        "# MIMIC-IV V3.1 Random Forest Model Card",
        "",
        "## Model Information",
        "",
        f"- Experiment: {EXPERIMENT_ID}",
        "- Algorithm: Random Forest",
        "- Intended use: Academic research only",
        "- Prediction target: In-hospital mortality",
        "- Observation window: First 24 hours of ICU stay",
        "- Probability method: Uncalibrated",
        "- Threshold strategy: Maximum F2",
        f"- Locked threshold: {EXPECTED_THRESHOLD}",
        "",
        "## Dataset",
        "",
        "- Total ICU stays: 68,320",
        "- Total unique patients: 54,375",
        "- Training stays: 47,769",
        "- Validation stays: 10,186",
        "- Testing stays: 10,365",
        "",
        "## Final Test Performance",
        "",
        "| Metric | Estimate | Lower 95% CI | Upper 95% CI |",
        "|---|---:|---:|---:|",
    ]

    for metric in [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "f2_score",
        "balanced_accuracy",
        "brier_score",
        "log_loss",
        "brier_skill_score",
    ]:

        result = intervals[metric]

        lines.append(
            f"| {metric} "
            f"| {result['point_estimate']:.6f} "
            f"| {result['ci_lower']:.6f} "
            f"| {result['ci_upper']:.6f} |"
        )

    lines.extend([
        "",
        "## Confusion Matrix",
        "",
        "| Actual outcome | Predicted survival | Predicted mortality |",
        "|---|---:|---:|",
        "| Survival | 6512 | 2759 |",
        "| Mortality | 334 | 760 |",
        "",
        "## Statistical Uncertainty",
        "",
        "Patient-clustered bootstrap with 2,000 valid iterations.",
        "Confidence level: 95%.",
        "Sampling unit: subject_id.",
        "",
        "## Research Limitations",
        "",
    ])

    for limitation in config["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Disclaimer",
        "",
        config["disclaimer"],
        "",
        "## Integrity",
        "",
        f"Model SHA256: `{config['model']['sha256']}`",
    ])

    with file_path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))


# ============================================================
# 15. SAVE FINAL CONFIGURATION ARTIFACTS
# ============================================================

def save_final_artifacts(config):

    print_section("SAVING FINAL MODEL CONFIGURATION")

    # Never overwrite an existing completed configuration.

    OUTPUT_PATH.mkdir(
        parents=False,
        exist_ok=False
    )

    config_file = (
        OUTPUT_PATH / "final_model_config.json"
    )

    summary_file = (
        OUTPUT_PATH / "final_model_summary.csv"
    )

    model_card_file = (
        OUTPUT_PATH / "model_card.md"
    )

    fingerprint_file = (
        OUTPUT_PATH / "final_model_config.sha256"
    )

    manifest_file = (
        OUTPUT_PATH / "artifact_manifest.json"
    )

    save_json(config_file, config)

    save_model_summary(summary_file, config)

    save_model_card(model_card_file, config)

    config_hash = calculate_file_hash(config_file)

    fingerprint_file.write_text(
        config_hash + "\n",
        encoding="utf-8"
    )

    artifact_hashes = {}

    for file_path in [
        config_file,
        summary_file,
        model_card_file,
        fingerprint_file,
    ]:

        artifact_hashes[file_path.name] = (
            calculate_file_hash(file_path)
        )

    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "artifact_sha256": artifact_hashes,
    }

    save_json(manifest_file, manifest)

    manifest_hash = calculate_file_hash(manifest_file)

    manifest_fingerprint = (
        OUTPUT_PATH / "artifact_manifest.sha256"
    )

    manifest_fingerprint.write_text(
        manifest_hash + "\n",
        encoding="utf-8"
    )

    # Read the generated configuration back from disk.

    saved_config = load_json(config_file)

    require(
        saved_config == config,
        "Saved configuration differs from original"
    )

    require(
        calculate_file_hash(config_file) == config_hash,
        "Saved configuration fingerprint mismatch"
    )

    for filename, expected_hash in artifact_hashes.items():

        require(
            calculate_file_hash(
                OUTPUT_PATH / filename
            ) == expected_hash,
            f"Generated artifact verification failed: {filename}"
        )

        print(f"{filename}: PASSED")

    print(f"\nConfiguration SHA256: {config_hash}")
    print(f"Manifest SHA256: {manifest_hash}")
    print(f"Output directory: {OUTPUT_PATH}")

    return config_hash


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("\nMIMIC-IV V3.1 FINAL MODEL CONFIGURATION")
    print("=" * 70)

    require(
        EXPERIMENT_PATH.is_dir(),
        f"Experiment directory not found: {EXPERIMENT_PATH}"
    )

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            f"Configuration directory already exists: "
            f"{OUTPUT_PATH}\n"
            "Inspect and preserve the previous configuration."
        )

    # Record the original source fingerprints.

    original_provenance = build_source_provenance()

    # Validate the locked threshold.

    threshold_config, threshold_hash = (
        validate_threshold_configuration()
    )

    # Validate the trained model without loading it.

    model_path, model_hash = validate_model(
        threshold_config
    )

    # Validate calibration selection.

    calibration_metadata = validate_calibration(
        threshold_config
    )

    # Validate final test evaluation.

    (
        test_metadata,
        test_metadata_hash,
        test_artifacts
    ) = validate_test_evaluation()

    # Validate bootstrap evaluation.

    (
        bootstrap_metadata,
        bootstrap_metadata_hash,
        bootstrap_artifacts,
        confidence_intervals
    ) = validate_bootstrap_evaluation(
        test_metadata
    )

    # Consolidate the configuration.

    final_config = build_final_configuration(
        threshold_config=threshold_config,
        model_path=model_path,
        model_hash=model_hash,
        calibration_metadata=calibration_metadata,
        test_metadata=test_metadata,
        bootstrap_metadata=bootstrap_metadata,
        confidence_intervals=confidence_intervals,
        test_artifacts=test_artifacts,
        bootstrap_artifacts=bootstrap_artifacts,
        provenance=original_provenance
    )

    # Verify the consolidated configuration.

    validate_final_configuration(final_config)

    # Verify original artifacts remain unchanged.

    print_section("SOURCE ARTIFACT PRESERVATION")

    require(
        build_source_provenance() == original_provenance,
        "Source metadata changed during configuration"
    )

    require(
        calculate_file_hash(model_path) == model_hash,
        "Source model changed during configuration"
    )

    verify_artifacts(TEST_PATH, test_metadata)

    verify_artifacts(
        BOOTSTRAP_PATH,
        bootstrap_metadata
    )

    print("Source metadata unchanged: YES")
    print("Source model unchanged: YES")
    print("Source evaluation artifacts unchanged: YES")

    # Save final configuration.

    configuration_hash = save_final_artifacts(
        final_config
    )

    # Print final summary.

    print_section("FINAL RESEARCH MODEL SUMMARY")

    for metric in [
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "f2_score",
        "balanced_accuracy",
        "brier_score",
        "brier_skill_score",
    ]:

        result = confidence_intervals[metric]

        print(
            f"{metric:25s} "
            f"{result['point_estimate']:.6f} "
            f"(95% CI: "
            f"{result['ci_lower']:.6f} - "
            f"{result['ci_upper']:.6f})"
        )

    print_section("FINAL MODEL CONFIGURATION COMPLETED")

    print(f"Experiment: {EXPERIMENT_ID}")
    print("Model: random_forest")
    print("Model version: v3_1_random_forest")
    print("Probability method: uncalibrated")
    print("Threshold strategy: maximum_f2")
    print(f"Locked threshold: {EXPECTED_THRESHOLD}")
    print("Configuration status: LOCKED")
    print("Research-only restriction: ENABLED")
    print("Model loaded: NO")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print("Probability recalibrated: NO")
    print("New predictions generated: NO")
    print("Database accessed: NO")
    print("Existing agentic system modified: NO")
    print(f"Configuration SHA256: {configuration_hash}")
    print(f"Results directory: {OUTPUT_PATH}")
    print("Ready for Phase 9.5 Model Robustness Testing.")


if __name__ == "__main__":
    main()
