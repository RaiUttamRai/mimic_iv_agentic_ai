
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import uuid

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, fbeta_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)

# Import existing project helpers only inside load_validation_data(), so
# this module can also be tested with synthetic data without PostgreSQL.

PROJECT_DIR = Path(__file__).resolve().parents[3]
EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"
EXPERIMENT_DIR = PROJECT_DIR / "models" / "experiments" / "v3_1" / EXPERIMENT_ID
CONFIG_DIR = EXPERIMENT_DIR / "final_model_configuration"
CONFIG_SHA256 = "a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2"
ARTIFACT_MANIFEST_SHA256 = "2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c"
MODEL_SHA256 = "6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb"
DATASET_SHA256 = "00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85"
SPLIT_SHA256 = "ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a"
THRESHOLD = 0.10802850450870666
FEATURES = [
    "heart_rate_mean", "heart_rate_min", "heart_rate_max",
    "resp_rate_mean", "spo2_mean", "map_mean", "lactate_mean",
    "creatinine_mean", "hemoglobin_mean", "platelets_mean", "wbc_mean",
]
VITALS = FEATURES[:6]
LABS = FEATURES[6:]
TOL = 1e-10


def require(condition, message):
    """Do not use assert for checks that must remain active under python -O."""
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_file(path, expected):
    require(Path(path).is_file(), f"Required file missing: {path}")
    actual = sha256_file(path)
    require(actual == expected, f"SHA256 mismatch: {path}")
    return actual


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return json.load(file)


def verify_sidecar(path, expected):
    recorded = Path(path).read_text(encoding="utf-8-sig").strip().split()[0]
    require(recorded.lower() == expected, f"Sidecar mismatch: {path}")


def load_locked_model():
    print("\nLOCKED CONFIGURATION VALIDATION")
    print("=" * 60)
    config_path = CONFIG_DIR / "final_model_config.json"
    verify_file(config_path, CONFIG_SHA256)
    verify_sidecar(CONFIG_DIR / "final_model_config.sha256", CONFIG_SHA256)
    verify_file(CONFIG_DIR / "artifact_manifest.json", ARTIFACT_MANIFEST_SHA256)
    verify_sidecar(CONFIG_DIR / "artifact_manifest.sha256", ARTIFACT_MANIFEST_SHA256)
    config = read_json(config_path)

    require(config["configuration_status"] == "locked", "Configuration not locked")
    require(config["experiment_id"] == EXPERIMENT_ID, "Wrong experiment")
    require(config["prediction"]["threshold_locked"] is True, "Threshold not locked")
    require(config["prediction"]["threshold"] == THRESHOLD, "Threshold mismatch")
    require(config["features"]["columns"] == FEATURES, "Feature order mismatch")
    require(config["model"]["sha256"] == MODEL_SHA256, "Model SHA mismatch in config")
    require(config["model"]["probability_method"] == "uncalibrated", "Wrong probability method")
    require(config["model"]["positive_class"] == 1, "Wrong positive class")

    # Load only the previously verified trusted local artifact; never an
    # arbitrary, untrusted joblib file.
    model_path = EXPERIMENT_DIR / "random_forest.joblib"
    verify_file(model_path, MODEL_SHA256)
    model = joblib.load(model_path)
    require(list(model.feature_names_in_) == FEATURES, "Model feature order mismatch")
    require(list(model.classes_) == [0, 1], "Unexpected model classes")
    require(type(model.named_steps["classifier"]).__name__ == "RandomForestClassifier",
            "Unexpected classifier")
    transformed = model.named_steps["preprocessor"].get_feature_names_out()
    require(len(transformed) == 22, "Unexpected transformed feature count")
    print("Final configuration: PASSED")
    print("Artifact manifest fingerprint: PASSED")
    print("Model fingerprint and feature schema: PASSED")
    print(f"Locked threshold: {THRESHOLD:.17g}")
    return config, model, model_path


def load_validation_data():
    from app.ml.train_v3_1 import (
        load_data, load_split_metadata, verify_dataset_integrity,
        load_split_manifest, prepare_saved_splits, validate_splits,
    )

    print("\nDATASET AND SAVED SPLIT VALIDATION")
    print("=" * 60)
    df = load_data()
    metadata = load_split_metadata()
    dataset_hash = verify_dataset_integrity(df, metadata)
    manifest, manifest_hash = load_split_manifest(metadata)
    require(dataset_hash == DATASET_SHA256, "Locked dataset hash mismatch")
    require(manifest_hash == SPLIT_SHA256, "Locked split manifest hash mismatch")

    train_df, val_df, test_df = prepare_saved_splits(df, manifest)
    validate_splits(df, train_df, val_df, test_df)
    require(len(df) == 68320, "Unexpected dataset size")
    require((len(train_df), len(val_df), len(test_df)) == (47769, 10186, 10365),
            "Unexpected split sizes")
    require(val_df["subject_id"].nunique() == 8157, "Wrong validation patient count")
    require(val_df["stay_id"].is_unique, "Duplicate validation stay IDs")
    require(val_df["subject_id"].notna().all(), "Missing validation patient IDs")

    # Verify separation independently and do not predict on train/test rows.
    train_ids = set(train_df["subject_id"])
    val_ids = set(val_df["subject_id"])
    test_ids = set(test_df["subject_id"])
    require(not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids),
            "Patient overlap")

    y = pd.to_numeric(val_df["mortality_target"], errors="raise").to_numpy()
    require(np.isin(y, [0, 1]).all(), "Invalid validation outcome")
    require(int(y.sum()) == 1091, "Unexpected validation mortality count")

    X = val_df[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    X = X.reset_index(drop=True)
    require(not np.isinf(X.to_numpy()).any(), "Infinite feature values")
    print(f"Validation stays: {len(X):,}")
    print(f"Validation patients: {len(val_ids):,}")
    print(f"Validation mortality cases: {int(y.sum()):,}")
    print("Dataset, manifest and patient separation: PASSED")
    return X, y.astype(int)


def predict_probability(model, X):
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    require(p.shape == (len(X),), "Unexpected probability shape")
    require(np.isfinite(p).all(), "Non-finite probabilities")
    require(((p >= 0) & (p <= 1)).all(), "Probability outside [0, 1]")
    return p


def metrics(y, p):
    predicted = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1_score": f1_score(y, predicted, zero_division=0),
        "f2_score": fbeta_score(y, predicted, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "negative_predictive_value": tn / (tn + fn) if tn + fn else 0.0,
        "alert_rate": predicted.mean(),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "mean_probability": p.mean(),
    }


def validate_baseline(y, p, result):
    # Compare against the actual Phase 9.4.5 locked validation results.
    # Parallel tree summation can differ by ~1e-16 and a score exactly at
    # the cutoff can switch class; retain the exact >= rule, never round.
    expected = {
        "roc_auc": 0.7920263195952288,
        "average_precision": 0.37047524493186995,
        "brier_score": 0.08136013216718951,
        "log_loss": 0.28266722453068516,
    }
    for name, value in expected.items():
        require(math.isclose(float(result[name]), value, abs_tol=TOL, rel_tol=0),
                f"Baseline mismatch: {name}")
    boundary = np.abs(p - THRESHOLD) <= TOL
    expected_tp, expected_fp = 800, 2651
    require(abs(result["true_positives"] - expected_tp) <= int((boundary & (y == 1)).sum()),
            "Baseline true-positive mismatch beyond floating-point boundary")
    require(abs(result["false_positives"] - expected_fp) <= int((boundary & (y == 0)).sum()),
            "Baseline false-positive mismatch beyond floating-point boundary")
    info = {
        "probability_metrics_match_locked_validation": True,
        "near_threshold_stays": int(boundary.sum()),
        "true_positive_difference": int(result["true_positives"] - expected_tp),
        "false_positive_difference": int(result["false_positives"] - expected_fp),
        "absolute_tolerance": TOL,
    }
    print("Baseline verification: PASSED")
    print("Threshold boundary audit:", info)
    return info


def missing_scenarios():
    return [
        ("baseline", []),
        *[(f"missing_{feature}", [feature]) for feature in FEATURES],
        ("all_vitals_missing", VITALS),
        ("all_labs_missing", LABS),
        ("all_features_missing", FEATURES),
    ]


def run_scenarios(model, X, y, baseline_prob=None):
    if baseline_prob is None:
        baseline_prob = predict_probability(model, X)
    base_metrics = metrics(y, baseline_prob)
    base_class = baseline_prob >= THRESHOLD
    natural_missing = X.isna()
    rows, missing_rows = [], []

    for name, columns in missing_scenarios():
        modified = X.copy(deep=True)
        if columns:
            modified.loc[:, columns] = np.nan
        # An originally missing value must never become an observed value.
        require(not (natural_missing & modified.notna()).to_numpy().any(),
                "Natural missing values were overwritten")
        untouched = [c for c in FEATURES if c not in columns]
        require(modified[untouched].equals(X[untouched]), "Unmasked feature changed")
        require(modified[columns].isna().all().all(), "Mask not applied")
        newly_missing = modified.isna() & X.notna()
        affected = newly_missing.any(axis=1).to_numpy()
        # Same baseline scores by construction, no repeated baseline inference.
        p = predict_probability(model, modified) if columns else baseline_prob.copy()
        m = metrics(y, p)
        diff = p - baseline_prob
        cls = p >= THRESHOLD
        flips = cls != base_class
        row = {
            "scenario": name,
            "masked_features": ", ".join(columns),
            "masked_feature_count": len(columns),
            "newly_missing_cells": int(newly_missing.to_numpy().sum()),
            "affected_stays": int(affected.sum()),
            "missing_rate": float(modified.isna().to_numpy().mean()),
            "mean_signed_probability_change": float(diff.mean()),
            "mean_absolute_probability_change": float(np.abs(diff).mean()),
            "p95_absolute_probability_change": float(np.quantile(np.abs(diff), .95)),
            "max_absolute_probability_change": float(np.abs(diff).max()),
            "affected_stays_mean_absolute_change": (
                float(np.abs(diff[affected]).mean()) if affected.any() else 0.0
            ),
            "classification_flips": int(flips.sum()),
            "flip_rate": float(flips.mean()),
            "below_to_above": int((~base_class & cls).sum()),
            "above_to_below": int((base_class & ~cls).sum()),
            "diagnostic_only": name == "all_features_missing",
            **m,
        }
        for key in ("roc_auc", "average_precision", "f2_score", "recall",
                    "precision", "brier_score", "log_loss", "specificity"):
            row[f"delta_{key}"] = float(m[key] - base_metrics[key])
        rows.append(row)

        for feature in FEATURES:
            missing_rows.append({
                "scenario": name,
                "feature": feature,
                "original_missing": int(natural_missing[feature].sum()),
                "scenario_missing": int(modified[feature].isna().sum()),
                "newly_missing": int(newly_missing[feature].sum()),
                "scenario_missing_rate": float(modified[feature].isna().mean()),
            })
        print(
            f"{name:30} AUROC={m['roc_auc']:.4f} "
            f"AP={m['average_precision']:.4f} F2={m['f2_score']:.4f} "
            f"flips={row['classification_flips']:,}"
        )

    require(X.isna().equals(natural_missing), "Baseline missingness mutated")
    result = pd.DataFrame(rows)
    require(len(result) == 15, "Scenario coverage mismatch")
    require(result.iloc[0]["classification_flips"] == 0, "Baseline flips not zero")
    require(result.iloc[-1]["missing_rate"] == 1.0, "All-missing mask incomplete")
    require(np.isfinite(result.select_dtypes(include="number")).all().all(),
            "Non-finite numeric summary")
    return result, pd.DataFrame(missing_rows)


def create_plots(summary, output):
    labels = summary["scenario"].str.replace("missing_", "Missing ", n=1).tolist()
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 6))
    width = .25
    for position, key, label in [
        (-width, "roc_auc", "ROC-AUC"),
        (0, "average_precision", "Average precision"),
        (width, "f2_score", "F2"),
    ]:
        ax.bar(x + position, summary[key], width, label=label)
    ax.set_xticks(x, labels, rotation=55, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("V3.1 validation performance under missing-feature scenarios")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "missing_feature_performance.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(labels, 100 * summary["mean_absolute_probability_change"], color="#2879a8")
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute probability change (percentage points)")
    ax.set_title("Prediction sensitivity to missing inputs")
    fig.tight_layout()
    fig.savefig(output / "missing_feature_probability_changes.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(labels, summary["below_to_above"], label="Below to above")
    ax.barh(labels, summary["above_to_below"], left=summary["below_to_above"],
            label="Above to below")
    ax.invert_yaxis()
    ax.set_xlabel("Validation stays")
    ax.set_title("Classification changes at the fixed Maximum F2 threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "missing_feature_classification_flips.png", dpi=180)
    plt.close(fig)


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    print("\nMIMIC-IV V3.1 MISSING FEATURE ROBUSTNESS")
    print("=" * 60)
    config, model, model_path = load_locked_model()
    X, y = load_validation_data()
    X_original = X.copy(deep=True)
    print("\nBASELINE VALIDATION")
    p = predict_probability(model, X)
    baseline = metrics(y, p)
    baseline_check = validate_baseline(y, p, baseline)

    print("\nMISSING FEATURE SCENARIOS")
    print("=" * 60)
    summary, missingness = run_scenarios(model, X, y, p)
    require(X.equals(X_original), "Original input changed")

    print("\nROBUSTNESS SUMMARY")
    display = ["scenario", "roc_auc", "average_precision", "f2_score",
               "recall", "brier_score", "flip_rate", "affected_stays"]
    print(summary[display].round(4).to_string(index=False))

    single = summary[summary["masked_feature_count"] == 1]
    worst = single.loc[single["delta_roc_auc"].idxmin(), "scenario"]
    print(f"\nLargest single-feature ROC-AUC drop: {worst}")

    # A unique directory preserves all previous experimental outputs.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = EXPERIMENT_DIR / "robustness" / "missing_features" / run_id
    output.mkdir(parents=True, exist_ok=False)

    summary.to_csv(output / "missing_feature_summary.csv", index=False)
    missingness.to_csv(output / "missingness_by_feature.csv", index=False)
    create_plots(summary, output)

    # Recheck read-only source artifacts after completing the stress tests.
    verify_file(model_path, MODEL_SHA256)
    verify_file(CONFIG_DIR / "final_model_config.json", CONFIG_SHA256)
    verify_file(CONFIG_DIR / "artifact_manifest.json", ARTIFACT_MANIFEST_SHA256)
    artifact_hashes = {f.name: sha256_file(f) for f in sorted(output.iterdir()) if f.is_file()}
    metadata = {
        "evaluation_status": "completed",
        "phase": "9.5.1",
        "experiment_id": EXPERIMENT_ID,
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": config["model_version"],
        "model_sha256": MODEL_SHA256,
        "configuration_sha256": CONFIG_SHA256,
        "artifact_manifest_sha256": ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "split_manifest_sha256": SPLIT_SHA256,
        "threshold": THRESHOLD,
        "threshold_rule": "probability >= threshold",
        "probability_method": "uncalibrated",
        "evaluation_split": "validation",
        "validation_stays": len(X),
        "validation_patients": 8157,
        "mortality_cases": int(y.sum()),
        "feature_columns": FEATURES,
        "scenario_count": len(summary),
        "baseline_verification": baseline_check,
        "baseline_metrics": json_ready(baseline),
        "largest_single_feature_roc_auc_drop": str(worst),
        "all_missing_diagnostic_only": True,
        "notes": [
            "Artificial masks remove whole feature columns across validation stays.",
            "Existing missing values are preserved; the fitted imputer handles NaN.",
            "The original pipeline is neither retrained nor refitted.",
            "Missing-input scenarios do not reproduce every real-world missingness mechanism.",
            "All-missing results are offline diagnostics, not patient assessments.",
            "The fixed threshold is not optimized using these results.",
            "Internal validation robustness is not evidence of clinical safety.",
        ],
        "execution_constraints": {
            "model_retrained": False,
            "preprocessor_refitted": False,
            "threshold_changed": False,
            "probability_recalibrated": False,
            "test_set_predictions_performed": False,
            "existing_agentic_system_modified": False,
            "patient_level_outputs_saved": False,
        },
        "artifact_sha256": artifact_hashes,
        "source_code_sha256": sha256_file(Path(__file__)),
    }
    metadata_path = output / "missing_feature_robustness_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    metadata_hash = sha256_file(metadata_path)
    (output / "missing_feature_robustness_metadata.sha256").write_text(metadata_hash + "\n", encoding="ascii")
    print("\n" + "=" * 60)
    print("MISSING FEATURE ROBUSTNESS COMPLETED")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {metadata_hash}")
    print("Model and locked configuration unchanged.")
    print("No test-set predictions performed.")
    print("Research use only.")


if __name__ == "__main__":
    main()
