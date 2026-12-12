from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse the exact same verified model, split, threshold and metric functions
# as Phase 9.5.1. This does not run the previous phase's main().
from app.ml.missing_feature_robustness_v3_1 import (
    EXPERIMENT_ID, EXPERIMENT_DIR, CONFIG_DIR, CONFIG_SHA256,
    ARTIFACT_MANIFEST_SHA256, MODEL_SHA256, DATASET_SHA256, SPLIT_SHA256,
    THRESHOLD, FEATURES, VITALS, LABS,
    require, verify_file, sha256_file, load_locked_model,
    load_validation_data, predict_probability, metrics, validate_baseline,
    json_ready,
)

NOISE_LEVELS = (0.05, 0.10, 0.20)
REPETITIONS = 5
RANDOM_SEED = 42

GROUPS = {
    "all_features": FEATURES,
    "vitals_only": VITALS,
    "labs_only": LABS,
}

# One shared random perturbation per heart-rate summary triplet, so its
# original min <= mean <= max ordering is preserved when it already holds.
HEART_RATE = ["heart_rate_mean", "heart_rate_min", "heart_rate_max"]
SPO2 = "spo2_mean"

PROBABILITY_METRICS = ["roc_auc", "average_precision", "brier_score", "log_loss"]
CLASSIFICATION_METRICS = ["f2_score", "recall", "precision", "specificity",
                          "balanced_accuracy", "alert_rate"]


def perturb_features(X, group, magnitude, mode, replicate=0):
    """Return a new perturbed DataFrame and aggregate perturbation diagnostics.

    Random: per-stay, per-feature relative error uniform in [-magnitude,+magnitude].
    Bias up/down: every observed value in scope receives the same relative shift.
    NaNs stay NaN; SpO2 is capped at 100% (percentage-scale assumption).
    """
    require(group in GROUPS, "Unknown feature group")
    require(mode in ("random_uniform", "bias_up", "bias_down"), "Unknown mode")
    require(0 < magnitude < 1, "Invalid relative noise magnitude")
    columns = GROUPS[group]
    original = X[FEATURES].copy(deep=True)
    modified = original.copy(deep=True)

    # Same random draws across noise levels and target groups in each
    # replication make severity comparisons paired and reproducible.
    if mode == "random_uniform":
        rng = np.random.default_rng(RANDOM_SEED + replicate)
        unit_errors = rng.uniform(-1.0, 1.0, size=(len(original), len(FEATURES)))
        for name in HEART_RATE[1:]:
            unit_errors[:, FEATURES.index(name)] = unit_errors[:, FEATURES.index(HEART_RATE[0])]
        errors = magnitude * unit_errors[:, [FEATURES.index(c) for c in columns]]
    else:
        direction = 1.0 if mode == "bias_up" else -1.0
        errors = np.full((len(original), len(columns)), direction * magnitude)

    source_values = original[columns].to_numpy(dtype=float)
    new_values = source_values * (1.0 + errors)
    modified.loc[:, columns] = new_values

    capped_spo2 = 0
    if SPO2 in columns:
        capped_spo2 = int((modified[SPO2] > 100.0).sum())
        modified[SPO2] = modified[SPO2].clip(upper=100.0)

    require(modified.isna().equals(original.isna()), "Missingness changed")
    untouched = [c for c in FEATURES if c not in columns]
    require(modified[untouched].equals(original[untouched]), "Untargeted feature changed")
    require(not np.isinf(modified.to_numpy()).any(), "Infinite perturbed feature")
    require(modified[SPO2].dropna().between(0.0, 100.0).all(),
            "SpO2 outside percentage range; review input units")

    # Preserve valid pairwise heart-rate ordering, without inventing
    # corrections for pre-existing inconsistencies in source measurements.
    for low, high in [("heart_rate_min", "heart_rate_mean"),
                      ("heart_rate_mean", "heart_rate_max"),
                      ("heart_rate_min", "heart_rate_max")]:
        valid_before = original[low].notna() & original[high].notna() & (original[low] <= original[high])
        require((modified.loc[valid_before, low] <= modified.loc[valid_before, high]).all(),
                "Heart-rate ordering changed")

    final_values = modified[columns].to_numpy(dtype=float)
    observed = np.isfinite(source_values)
    changed = observed & (final_values != source_values)
    nonzero = observed & (source_values != 0)
    relative_errors = np.abs((final_values[nonzero] - source_values[nonzero]) / source_values[nonzero])
    require((relative_errors <= magnitude + 1e-12).all(),
            "Realized noise exceeds intended magnitude")

    diagnostics = {
        "observed_target_cells": int(observed.sum()),
        "changed_cells": int(changed.sum()),
        "affected_stays": int(changed.any(axis=1).sum()),
        "spo2_capped_cells": capped_spo2,
        "mean_realized_absolute_relative_error": float(relative_errors.mean()) if relative_errors.size else 0.0,
        "max_realized_absolute_relative_error": float(relative_errors.max()) if relative_errors.size else 0.0,
    }
    return modified, diagnostics


def paired_metrics(y, probabilities, baseline_probability, baseline_metrics):
    result = dict(metrics(y, probabilities))
    before = baseline_probability >= THRESHOLD
    after = probabilities >= THRESHOLD
    delta = probabilities - baseline_probability
    abs_delta = np.abs(delta)

    result.update({
        "mean_signed_probability_change": float(delta.mean()),
        "mean_absolute_probability_change": float(abs_delta.mean()),
        "p95_absolute_probability_change": float(np.quantile(abs_delta, .95)),
        "max_absolute_probability_change": float(abs_delta.max()),
        "classification_flips": int((before != after).sum()),
        "flip_rate": float((before != after).mean()),
        "below_to_above": int((~before & after).sum()),
        "above_to_below": int((before & ~after).sum()),
    })
    require(result["classification_flips"] == result["below_to_above"] + result["above_to_below"],
            "Flip count mismatch")
    for name in PROBABILITY_METRICS + CLASSIFICATION_METRICS:
        result[f"delta_{name}"] = float(result[name] - baseline_metrics[name])
    return result


def summarize_runs(runs):
    keys = ["scenario", "mode", "feature_group", "noise_percent"]
    numeric = [name for name in runs.select_dtypes(include="number").columns
               if name not in ("noise_percent", "replicate")]
    grouped = runs.groupby(keys, sort=False, dropna=False)
    averages = grouped[numeric].mean().add_suffix("_mean")
    # Sample SD quantifies differences across random perturbation draws,
    # not population-level confidence intervals.
    deviations = grouped[numeric].std(ddof=1).add_suffix("_sd")
    counts = grouped.size().rename("repetitions")
    return pd.concat([counts, averages, deviations], axis=1).reset_index()


def run_experiments(model, X, y, baseline_probability):
    X_original = X.copy(deep=True)
    baseline = metrics(y, baseline_probability)
    results = []

    def add_result(name, mode, group, magnitude, replicate, p, diagnostics):
        row = {
            "scenario": name, "mode": mode, "feature_group": group,
            "noise_percent": round(100 * magnitude, 8), "replicate": replicate,
            **diagnostics,
            **paired_metrics(y, p, baseline_probability, baseline),
        }
        results.append(row)

    add_result("baseline", "none", "none", 0.0, 0, baseline_probability, {
        "observed_target_cells": 0, "changed_cells": 0, "affected_stays": 0,
        "spo2_capped_cells": 0, "mean_realized_absolute_relative_error": 0.0,
        "max_realized_absolute_relative_error": 0.0,
    })
    print("\nRANDOM MEASUREMENT PERTURBATIONS")
    print("=" * 60)
    for group in GROUPS:
        for level in NOISE_LEVELS:
            name = f"{group}_random_{int(level * 100)}pct"
            for replicate in range(REPETITIONS):
                noisy, diagnostics = perturb_features(X, group, level, "random_uniform", replicate)
                p = predict_probability(model, noisy)
                add_result(name, "random_uniform", group, level, replicate + 1, p, diagnostics)
            print(f"{name}: {REPETITIONS} replications completed")

    print("\nSYSTEMATIC MEASUREMENT BIAS")
    print("=" * 60)
    for level in NOISE_LEVELS:
        for mode in ("bias_up", "bias_down"):
            name = f"all_features_{mode}_{int(level * 100)}pct"
            noisy, diagnostics = perturb_features(X, "all_features", level, mode)
            p = predict_probability(model, noisy)
            add_result(name, mode, "all_features", level, 0, p, diagnostics)
            print(f"{name}: completed")

    require(X.equals(X_original), "Original validation data changed")
    runs = pd.DataFrame(results)
    expected = 1 + len(GROUPS) * len(NOISE_LEVELS) * REPETITIONS + 2 * len(NOISE_LEVELS)
    require(len(runs) == expected, "Run count mismatch")
    require(np.isfinite(runs.select_dtypes(include="number").to_numpy()).all(),
            "Non-finite run metrics")
    summary = summarize_runs(runs)
    require(len(summary) == 1 + len(GROUPS) * len(NOISE_LEVELS) + 2 * len(NOISE_LEVELS),
            "Scenario count mismatch")
    require(summary.iloc[0]["classification_flips_mean"] == 0, "Baseline flip check failed")
    return runs, summary


def create_plots(summary, output):
    baseline = summary[summary["mode"] == "none"].iloc[0]
    random_rows = summary[summary["mode"] == "random_uniform"]
    colors = {"all_features": "#2563eb", "vitals_only": "#d97706", "labs_only": "#059669"}
    labels = {"all_features": "All features", "vitals_only": "Vital signs", "labs_only": "Labs"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, metric, label in zip(
        axes, ("roc_auc", "average_precision", "f2_score"), ("ROC-AUC", "Average precision", "F2")
    ):
        ax.axhline(float(baseline[f"{metric}_mean"]), ls="--", color="gray", label="Baseline")
        for group, color in colors.items():
            subset = random_rows[random_rows["feature_group"] == group].sort_values("noise_percent")
            ax.errorbar(subset["noise_percent"], subset[f"{metric}_mean"],
                        yerr=subset[f"{metric}_sd"], marker="o", capsize=3,
                        color=color, label=labels[group])
        ax.set_title(label)
        ax.set_xlabel("Maximum relative noise (%)")
        ax.grid(alpha=.2)
        ax.set_xticks([5, 10, 20])
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation performance under random measurement perturbations (mean ± SD)")
    fig.tight_layout()
    fig.savefig(output / "measurement_noise_performance.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, ylabel in [
        (axes[0], "mean_absolute_probability_change", "Mean absolute change (percentage points)"),
        (axes[1], "flip_rate", "Classification flip rate (%)"),
    ]:
        for group, color in colors.items():
            subset = random_rows[random_rows["feature_group"] == group].sort_values("noise_percent")
            ax.errorbar(subset["noise_percent"], 100 * subset[f"{metric}_mean"],
                        yerr=100 * subset[f"{metric}_sd"], marker="o", capsize=3,
                        color=color, label=labels[group])
        ax.set_xlabel("Maximum relative noise (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Paired prediction sensitivity (mean ± SD)")
    fig.tight_layout()
    fig.savefig(output / "measurement_noise_prediction_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, label in [(axes[0], "recall", "Recall"), (axes[1], "f2_score", "F2")]:
        ax.axhline(float(baseline[f"{metric}_mean"]), ls="--", color="gray", label="Baseline")
        for mode, color, name in [("bias_up", "#b45309", "Upward bias"), ("bias_down", "#2563eb", "Downward bias")]:
            subset = summary[summary["mode"] == mode].sort_values("noise_percent")
            ax.plot(subset["noise_percent"], subset[f"{metric}_mean"], marker="o", color=color, label=name)
        ax.set_title(label)
        ax.set_xlabel("Systematic relative bias magnitude (%)")
        ax.set_xticks([5, 10, 20])
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Systematic measurement bias across all features")
    fig.tight_layout()
    fig.savefig(output / "measurement_noise_systematic_bias.png", dpi=180)
    plt.close(fig)


def main():
    print("\nMIMIC-IV V3.1 MEASUREMENT NOISE ROBUSTNESS")
    print("=" * 60)
    config, model, model_path = load_locked_model()
    X, y = load_validation_data()

    require(X[SPO2].dropna().between(0.0, 100.0).all(),
            "Unexpected SpO2 values; verify units before stress testing")
    baseline_probability = predict_probability(model, X)
    baseline_metrics = metrics(y, baseline_probability)
    baseline_check = validate_baseline(y, baseline_probability, baseline_metrics)

    runs, summary = run_experiments(model, X, y, baseline_probability)
    display = ["scenario", "repetitions", "roc_auc_mean", "average_precision_mean",
               "f2_score_mean", "recall_mean", "brier_score_mean", "flip_rate_mean",
               "mean_absolute_probability_change_mean"]
    print("\nROBUSTNESS SUMMARY")
    print("=" * 60)
    print(summary[display].round(4).to_string(index=False))
    worst = summary.loc[summary["roc_auc_mean"].idxmin(), "scenario"]
    print(f"\nLowest scenario mean ROC-AUC: {worst}")

    # A unique run directory preserves all prior robustness results.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = EXPERIMENT_DIR / "robustness" / "measurement_noise" / run_id
    output.mkdir(parents=True, exist_ok=False)
    runs.to_csv(output / "measurement_noise_runs.csv", index=False)
    # Single-run scenarios have undefined sample SD, represented by blank
    # CSV cells rather than claiming zero uncertainty.
    summary.to_csv(output / "measurement_noise_summary.csv", index=False)
    create_plots(summary, output)

    verify_file(model_path, MODEL_SHA256)
    verify_file(CONFIG_DIR / "final_model_config.json", CONFIG_SHA256)
    verify_file(CONFIG_DIR / "artifact_manifest.json", ARTIFACT_MANIFEST_SHA256)
    hashes = {f.name: sha256_file(f) for f in sorted(output.iterdir()) if f.is_file()}
    metadata = {
        "evaluation_status": "completed",
        "phase": "9.5.2",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": EXPERIMENT_ID,
        "model_version": config["model_version"],
        "model_sha256": MODEL_SHA256,
        "configuration_sha256": CONFIG_SHA256,
        "artifact_manifest_sha256": ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "split_manifest_sha256": SPLIT_SHA256,
        "source_code_sha256": sha256_file(Path(__file__)),
        "threshold": THRESHOLD,
        "threshold_rule": "probability >= threshold",
        "probability_method": "uncalibrated",
        "evaluation_split": "validation",
        "validation_stays": len(X),
        "validation_patients": 8157,
        "mortality_cases": int(y.sum()),
        "random_seed": RANDOM_SEED,
        "noise_levels": list(NOISE_LEVELS),
        "random_repetitions_per_scenario": REPETITIONS,
        "random_distribution": "uniform relative error bounded by +/- magnitude",
        "systematic_bias": "all observed features shifted up or down by magnitude",
        "feature_groups": GROUPS,
        "heart_rate_shared_random_multiplier": True,
        "spo2_upper_bound": 100.0,
        "natural_missing_values_preserved": True,
        "scenario_count": len(summary),
        "total_runs_including_baseline": len(runs),
        "baseline_verification": baseline_check,
        "baseline_metrics": json_ready(baseline_metrics),
        "lowest_mean_roc_auc_scenario": str(worst),
        "limitations": [
            "Hypothetical stress-test magnitudes, not verified medical-device error ranges.",
            "Perturbations are applied to aggregated first-24-hour features, not raw time series.",
            "Zero-valued observations do not change under proportional perturbations.",
            "SpO2 clipping limits realized positive perturbations near 100%.",
            "Replicate SD reflects random perturbation variability, not confidence intervals.",
            "Internal validation only; these results do not establish clinical safety."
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
        "artifact_sha256": hashes,
    }
    path = output / "measurement_noise_robustness_metadata.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fingerprint = sha256_file(path)
    (output / "measurement_noise_robustness_metadata.sha256").write_text(fingerprint + "\n", encoding="ascii")

    print("\n" + "=" * 60)
    print("MEASUREMENT NOISE ROBUSTNESS COMPLETED")
    print(f"Scenarios: {len(summary)} | Total evaluations: {len(runs)}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {fingerprint}")
    print("Model and locked configuration unchanged.")
    print("No test-set predictions performed.")
    print("Research use only.")


if __name__ == "__main__":
    main()
