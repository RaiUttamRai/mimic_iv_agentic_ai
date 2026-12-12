from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
import json
import math
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.ml.missing_feature_robustness_v3_1 import (
    EXPERIMENT_ID, EXPERIMENT_DIR, CONFIG_DIR, CONFIG_SHA256,
    ARTIFACT_MANIFEST_SHA256, MODEL_SHA256, DATASET_SHA256, SPLIT_SHA256,
    THRESHOLD, FEATURES, require, verify_file, sha256_file, load_locked_model,
    predict_probability, metrics, validate_baseline, json_ready,
)

LOW_Q, HIGH_Q = 0.01, 0.99
MAX_ABS_VALUE = 1e12  # Conservative engineering bound, not a clinical cutoff.
HEART = ["heart_rate_min", "heart_rate_mean", "heart_rate_max"]
HR_PAIRS = [("heart_rate_min", "heart_rate_mean"),
            ("heart_rate_mean", "heart_rate_max"),
            ("heart_rate_min", "heart_rate_max")]


def load_training_validation():
    from app.ml.train_v3_1 import (
        load_data, load_split_metadata, verify_dataset_integrity,
        load_split_manifest, prepare_saved_splits, validate_splits,
    )
    print("\nDATASET AND SPLIT VALIDATION")
    print("=" * 60)
    df = load_data()
    md = load_split_metadata()
    require(verify_dataset_integrity(df, md) == DATASET_SHA256, "Dataset fingerprint mismatch")
    manifest, manifest_hash = load_split_manifest(md)
    require(manifest_hash == SPLIT_SHA256, "Manifest fingerprint mismatch")
    train, val, test = prepare_saved_splits(df, manifest)
    validate_splits(df, train, val, test)
    require(len(df) == 68320, "Dataset size mismatch")
    require((len(train), len(val), len(test)) == (47769, 10186, 10365), "Split sizes mismatch")
    for frame, n_patients in [(train, 38061), (val, 8157), (test, 8157)]:
        require(frame["subject_id"].notna().all(), "Missing subject ID")
        require(frame["subject_id"].nunique() == n_patients, "Patient count mismatch")
        require(frame["stay_id"].is_unique, "Duplicate stay ID")
    groups = [set(s["subject_id"]) for s in (train, val, test)]
    require(not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]),
            "Patient overlap")
    def feature_frame(frame):
        x = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float).reset_index(drop=True)
        require(not np.isinf(x.to_numpy()).any(), "Infinite source feature")
        return x
    X_train, X_val = feature_frame(train), feature_frame(val)
    y = pd.to_numeric(val["mortality_target"], errors="raise").to_numpy()
    require(np.isin(y, [0, 1]).all() and int(y.sum()) == 1091, "Invalid validation outcomes")
    print(f"Reference training stays: {len(X_train):,}")
    print(f"Validation stays: {len(X_val):,}")
    print("Test features are not used for predictions or reference ranges.")
    return X_train, X_val, y.astype(int)


def training_reference_ranges(X_train):
    rows = []
    for name in FEATURES:
        series = X_train[name].dropna()
        legal = series.between(0, MAX_ABS_VALUE)
        if name == "spo2_mean":
            legal &= series <= 100.0
        observed = series[legal]
        require(not observed.empty, f"No structurally valid training observations: {name}")
        rows.append({
            "feature": name,
            "observed_training_count": int(len(series)),
            "excluded_outside_basic_domain": int((~legal).sum()),
            "reference_count": int(len(observed)),
            "min_observed": float(observed.min()),
            "p01": float(observed.quantile(LOW_Q)),
            "median": float(observed.median()),
            "p99": float(observed.quantile(HIGH_Q)),
            "max_observed": float(observed.max()),
        })
    return pd.DataFrame(rows).set_index("feature")


def validate_payload(payload, reference):
    """Pure research input guard; no model call.

    All keys required. JSON null (Python None) represents a missing value.
    Reject nonnumbers, booleans, nonfinite values and inconsistent domains.
    Empirical tail warnings alone do not reject a research input.
    """
    errors, warnings, normalized = [], [], {}
    if not isinstance(payload, Mapping):
        return {"status": "rejected", "errors": ["payload_not_mapping"], "warnings": [],
                "normalized": None, "missing_count": None}
    for name in FEATURES:
        if name not in payload:
            errors.append(f"missing_key:{name}")
    if any(k not in FEATURES for k in payload):
        errors.append("unexpected_feature_keys")

    for name in FEATURES:
        if name not in payload:
            continue
        value = payload[name]
        if value is None:
            normalized[name] = None
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            errors.append(f"invalid_numeric_type:{name}")
            continue
        try:
            v = float(value)
        except (ValueError, TypeError, OverflowError):
            errors.append(f"numeric_overflow:{name}")
            continue
        if not math.isfinite(v):
            errors.append(f"nonfinite_value:{name}")
            continue
        if v < 0:
            errors.append(f"negative_value:{name}")
            continue
        if v > MAX_ABS_VALUE:
            errors.append(f"technical_value_limit:{name}")
            continue
        if name == "spo2_mean" and v > 100.0:
            errors.append(f"percentage_out_of_range:{name}")
            continue
        normalized[name] = v
        if v < float(reference.loc[name, "p01"]):
            warnings.append(f"below_training_p01:{name}")
        if v > float(reference.loc[name, "p99"]):
            warnings.append(f"above_training_p99:{name}")

    for low, high in HR_PAIRS:
        if normalized.get(low) is not None and normalized.get(high) is not None:
            if normalized[low] > normalized[high]:
                errors.append(f"inconsistent_heart_rate:{low}>{high}")

    missing_count = sum(v is None for v in normalized.values())
    if len(normalized) == len(FEATURES) and missing_count == len(FEATURES):
        errors.append("all_features_missing")
    elif missing_count:
        warnings.append("partial_missingness")

    status = "rejected" if errors else ("accepted_with_warning" if warnings else "accepted")
    return {"status": status, "errors": errors, "warnings": warnings,
            "normalized": normalized if not errors else None, "missing_count": missing_count}


def guarded_prediction(model, payload, reference):
    result = validate_payload(payload, reference)
    if result["status"] == "rejected":
        return {**result, "probability": None, "predicted_class": None, "prediction_performed": False}
    # Only accepted inputs are converted to the pipeline's expected dataframe.
    x = pd.DataFrame([{name: np.nan if result["normalized"][name] is None
                       else result["normalized"][name] for name in FEATURES}], columns=FEATURES)
    prob = float(predict_probability(model, x)[0])
    return {**result, "probability": prob,
            "predicted_class": int(prob >= THRESHOLD), "prediction_performed": True}


class CountingPredictor:
    """Records how many inference calls reach the real fitted pipeline."""
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        return self.model.predict_proba(x)


def median_payload(reference):
    base = {name: float(reference.loc[name, "median"]) for name in FEATURES}
    # Marginal medians can use different observed rows. Enforce ordering for
    # this synthetic reference vector only, not for recorded patient data.
    ordered = sorted(base[name] for name in HEART)
    base.update(dict(zip(HEART, ordered)))
    return base


def run_invalid_tests(model, base, reference):
    def changed(name, value):
        return {**base, name: value}
    missing_key = dict(base)
    del missing_key["creatinine_mean"]
    cases = [
        ("missing_required_key", missing_key, "missing_key:creatinine_mean"),
        ("unexpected_extra_key", {**base, "unknown_feature": 1}, "unexpected_feature_keys"),
        ("not_mapping", [1, 2, 3], "payload_not_mapping"),
        ("numeric_string", changed("heart_rate_mean", "80"), "invalid_numeric_type:heart_rate_mean"),
        ("text_value", changed("lactate_mean", "unknown"), "invalid_numeric_type:lactate_mean"),
        ("boolean_value", changed("spo2_mean", True), "invalid_numeric_type:spo2_mean"),
        ("nested_array", changed("wbc_mean", [7, 8]), "invalid_numeric_type:wbc_mean"),
        ("nested_object", changed("map_mean", {"value": 80}), "invalid_numeric_type:map_mean"),
        ("nan_value", changed("creatinine_mean", float("nan")), "nonfinite_value:creatinine_mean"),
        ("positive_infinity", changed("lactate_mean", float("inf")), "nonfinite_value:lactate_mean"),
        ("negative_infinity", changed("platelets_mean", float("-inf")), "nonfinite_value:platelets_mean"),
        ("negative_lab", changed("creatinine_mean", -1.0), "negative_value:creatinine_mean"),
        ("negative_vital", changed("resp_rate_mean", -10.0), "negative_value:resp_rate_mean"),
        ("spo2_over_100", changed("spo2_mean", 150.0), "percentage_out_of_range:spo2_mean"),
        ("overflow_integer", changed("wbc_mean", 10**400), "numeric_overflow:wbc_mean"),
        ("technical_value_limit", changed("hemoglobin_mean", 1e100), "technical_value_limit:hemoglobin_mean"),
        ("mean_below_min", {**base, "heart_rate_min": 110, "heart_rate_mean": 70,
                           "heart_rate_max": 130}, "inconsistent_heart_rate:heart_rate_min>heart_rate_mean"),
        ("max_below_mean", {**base, "heart_rate_min": 60, "heart_rate_mean": 110,
                           "heart_rate_max": 90}, "inconsistent_heart_rate:heart_rate_mean>heart_rate_max"),
        ("inconsistent_partial_hr", {**base, "heart_rate_min": 110, "heart_rate_mean": None,
                                    "heart_rate_max": 80}, "inconsistent_heart_rate:heart_rate_min>heart_rate_max"),
        ("all_features_null", dict.fromkeys(FEATURES), "all_features_missing"),
    ]
    proxy = CountingPredictor(model)
    rows = []
    print("\nINVALID INPUT REJECTION TESTS")
    print("=" * 60)
    for name, payload, expected in cases:
        before = proxy.calls
        result = guarded_prediction(proxy, payload, reference)
        require(result["status"] == "rejected", f"Invalid payload not rejected: {name}")
        require(expected in result["errors"], f"Unexpected rejection reason: {name}")
        require(proxy.calls == before and not result["prediction_performed"], f"Model called on invalid input: {name}")
        require(result["probability"] is None and result["predicted_class"] is None, "Invalid prediction returned")
        rows.append({"scenario": name, "expected_status": "rejected", "status": result["status"],
                     "expected_error": expected, "errors": "; ".join(result["errors"]),
                     "prediction_performed": False, "test_passed": True})
        print(f"{name}: PASSED (rejected before prediction)")
    require(proxy.calls == 0, "Invalid scenarios invoked the real model")
    return pd.DataFrame(rows)


def tail_value(reference, name, direction):
    lo = float(reference.loc[name, "p01"])
    hi = float(reference.loc[name, "p99"])
    span = max(hi - lo, abs(hi) * 0.01, 1e-6)
    v = max(0.0, lo - 0.5 * span) if direction == "low" else min(MAX_ABS_VALUE, hi + 0.5 * span)
    return min(v, 100.0) if name == "spo2_mean" else v


def run_valid_extreme_tests(model, base, reference):
    scenarios = [("synthetic_median_reference", "reference", "none", base),
                 ("partial_missing_creatinine", "missing", "creatinine_mean",
                  {**base, "creatinine_mean": None})]
    for direction in ("low", "high"):
        mean_value = tail_value(reference, "heart_rate_mean", direction)
        # Set a common multiplier for the three related summaries.
        if base["heart_rate_mean"] > 0:
            multiplier = mean_value / base["heart_rate_mean"]
            values = {name: base[name] * multiplier for name in HEART}
            # Protect engineering limit while retaining ordering.
            values = {name: min(MAX_ABS_VALUE, v) for name, v in values.items()}
        else:
            values = dict.fromkeys(HEART, mean_value)
        scenarios.append((f"heart_rate_group_{direction}", direction, "heart_rate_group",
                          {**base, **values}))
        for name in FEATURES:
            if name in HEART:
                continue
            scenarios.append((f"{name}_{direction}", direction, name,
                              {**base, name: tail_value(reference, name, direction)}))

    proxy = CountingPredictor(model)
    rows = []
    reference_probability = None
    print("\nSTRUCTURALLY VALID SYNTHETIC EXTREME TESTS")
    print("=" * 60)
    for name, direction, feature, payload in scenarios:
        result = guarded_prediction(proxy, payload, reference)
        require(result["status"] != "rejected", f"Synthetic valid case rejected: {name}: {result['errors']}")
        require(result["prediction_performed"], f"No prediction for accepted case: {name}")
        if reference_probability is None:
            reference_probability = result["probability"]
        p = result["probability"]
        rows.append({
            "scenario": name, "direction": direction, "feature": feature,
            "status": result["status"], "warning_count": len(result["warnings"]),
            "warnings": "; ".join(result["warnings"]),
            "probability": p, "predicted_class": result["predicted_class"],
            "reference_probability": reference_probability,
            "probability_change": p - reference_probability,
            "absolute_probability_change": abs(p - reference_probability),
            "classification_flipped": int((p >= THRESHOLD) != (reference_probability >= THRESHOLD)),
            "prediction_performed": True,
        })
        print(f"{name:35} {result['status']:24} probability={p:.4f}")
    require(proxy.calls == len(scenarios), "Valid case inference count mismatch")
    return pd.DataFrame(rows)


def audit_validation_inputs(X, reference):
    """Check the prototype guard on natural recorded inputs, without scoring rows
    individually or exporting patient identifiers or individual input values."""
    statuses, errors, warnings = Counter(), Counter(), Counter()
    for values in X[FEATURES].itertuples(index=False, name=None):
        # DB/pandas NaN becomes JSON null. External raw NaN is still rejected.
        payload = {name: None if pd.isna(value) else float(value)
                   for name, value in zip(FEATURES, values)}
        result = validate_payload(payload, reference)
        statuses[result["status"]] += 1
        errors.update(set(result["errors"]))
        warnings.update(set(result["warnings"]))
    require(sum(statuses.values()) == len(X), "Validation audit coverage mismatch")
    summary = pd.DataFrame([
        {"status": name, "stays": int(statuses[name]), "rate": statuses[name] / len(X)}
        for name in ["accepted", "accepted_with_warning", "rejected"]
    ])
    reason_rows = []
    for kind, counter in [("error", errors), ("warning", warnings)]:
        for code, count in counter.most_common():
            reason_rows.append({"kind": kind, "reason": code, "stays": count, "rate": count / len(X)})
    reasons = pd.DataFrame(reason_rows, columns=["kind", "reason", "stays", "rate"])
    print("\nNATURAL VALIDATION INPUT AUDIT")
    print("=" * 60)
    print(summary.to_string(index=False))
    if not reasons.empty:
        print(reasons.to_string(index=False))
    return summary, reasons


def create_plots(extreme, natural, output):
    cases = extreme[extreme["scenario"] != "synthetic_median_reference"]
    fig, ax = plt.subplots(figsize=(11, 9))
    values = 100 * cases["probability_change"]
    colors = ["#d97706" if x >= 0 else "#2563eb" for x in values]
    ax.barh(cases["scenario"], values, color=colors)
    ax.axvline(0, color="gray")
    ax.invert_yaxis()
    ax.set_xlabel("Change from synthetic median reference (percentage points)")
    ax.set_title("Extreme-input sensitivity (synthetic inputs, not patient outcomes)")
    fig.tight_layout()
    fig.savefig(output / "extreme_input_probability_changes.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(natural["status"], natural["stays"], color=["#059669", "#d97706", "#b91c1c"])
    ax.bar_label(bars)
    ax.set_ylabel("Validation stays")
    ax.set_title("Prototype input guard coverage on natural validation data")
    ax.set_ylim(0, max(1, int(natural["stays"].max() * 1.15)))
    fig.tight_layout()
    fig.savefig(output / "validation_input_guard_coverage.png", dpi=180)
    plt.close(fig)


def main():
    print("\nMIMIC-IV V3.1 EXTREME AND INVALID INPUT TESTING")
    print("=" * 60)
    config, model, model_path = load_locked_model()
    X_train, X_val, y = load_training_validation()
    baseline = predict_probability(model, X_val)  # reproduce earlier offline experiment only
    baseline_metrics = metrics(y, baseline)
    baseline_check = validate_baseline(y, baseline, baseline_metrics)

    reference = training_reference_ranges(X_train)
    print("\nEMPIRICAL TRAINING REFERENCE RANGES (NOT CLINICAL LIMITS)")
    print("=" * 60)
    print(reference[["reference_count", "p01", "median", "p99"]].round(4).to_string())
    base = median_payload(reference)
    invalid = run_invalid_tests(model, base, reference)
    extreme = run_valid_extreme_tests(model, base, reference)
    natural, reasons = audit_validation_inputs(X_val, reference)
    require(len(invalid) == 20, "Invalid test count mismatch")
    require(len(extreme) == 20, "Valid synthetic test count mismatch")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = EXPERIMENT_DIR / "robustness" / "extreme_invalid_inputs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    reference.to_csv(output / "training_reference_ranges.csv")
    invalid.to_csv(output / "invalid_input_test_results.csv", index=False)
    extreme.to_csv(output / "synthetic_extreme_input_results.csv", index=False)
    natural.to_csv(output / "validation_guard_summary.csv", index=False)
    reasons.to_csv(output / "validation_guard_reasons.csv", index=False)
    create_plots(extreme, natural, output)

    verify_file(model_path, MODEL_SHA256)
    verify_file(CONFIG_DIR / "final_model_config.json", CONFIG_SHA256)
    verify_file(CONFIG_DIR / "artifact_manifest.json", ARTIFACT_MANIFEST_SHA256)
    hashes = {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}
    md = {
        "evaluation_status": "completed",
        "phase": "9.5.3",
        "experiment_id": EXPERIMENT_ID,
        "model_version": config["model_version"],
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_sha256": MODEL_SHA256,
        "configuration_sha256": CONFIG_SHA256,
        "artifact_manifest_sha256": ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "split_manifest_sha256": SPLIT_SHA256,
        "source_code_sha256": sha256_file(Path(__file__)),
        "threshold": THRESHOLD,
        "threshold_rule": "probability >= threshold",
        "probability_method": "uncalibrated",
        "training_reference_stays": len(X_train),
        "validation_stays": len(X_val),
        "validation_mortality_cases": int(y.sum()),
        "reference_quantiles": [LOW_Q, HIGH_Q],
        "reference_source": "training only; structurally valid observed values",
        "technical_value_limit": MAX_ABS_VALUE,
        "all_feature_keys_required": True,
        "missing_value_representation": "JSON null",
        "natural_validation_guard_counts": {
            r["status"]: int(r["stays"]) for _, r in natural.iterrows()
        },
        "invalid_cases": len(invalid),
        "invalid_cases_rejected": int(invalid["test_passed"].sum()),
        "invalid_cases_model_calls": 0,
        "valid_synthetic_cases": len(extreme),
        "baseline_verification": baseline_check,
        "baseline_metrics": json_ready(baseline_metrics),
        "execution_constraints": {
            "model_retrained": False, "preprocessor_refitted": False,
            "threshold_changed": False, "probability_recalibrated": False,
            "test_set_predictions_performed": False,
            "existing_agentic_system_modified": False,
            "patient_level_outputs_saved": False,
        },
        "limitations": [
            "Nonnegative domain, SpO2 percentage scale, heart-rate ordering and a technical magnitude limit are prototype checks, not comprehensive clinical validity rules.",
            "P01/P99 are training-cohort distribution boundaries, not normal physiological ranges.",
            "Synthetic tail input predictions have no observed outcomes and cannot estimate accuracy, calibration or safety.",
            "Warnings do not establish diagnosis or clinical risk. A valid payload is not necessarily clinically plausible.",
            "The locked baseline is reproduced offline; prototype guard coverage does not modify the prior evaluation.",
            "No agent/API enforcement has been installed in this phase."
        ],
        "artifact_sha256": hashes,
    }
    path = output / "extreme_invalid_input_metadata.json"
    path.write_text(json.dumps(md, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "extreme_invalid_input_metadata.sha256").write_text(sha256_file(path) + "\n", encoding="ascii")

    print("\n" + "=" * 60)
    print("EXTREME AND INVALID INPUT TESTING COMPLETED")
    print(f"Invalid cases rejected before prediction: {len(invalid)}/{len(invalid)}")
    print(f"Valid synthetic cases evaluated: {len(extreme)}")
    print(f"Natural validation rows audited: {len(X_val):,}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {sha256_file(path)}")
    print("Model, threshold and agents unchanged. No test-set predictions performed.")
    print("Research use only.")


if __name__ == "__main__":
    main()
