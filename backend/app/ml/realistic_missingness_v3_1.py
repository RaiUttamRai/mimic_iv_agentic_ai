from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.ml.missing_feature_robustness_v3_1 import (
    EXPERIMENT_ID, EXPERIMENT_DIR, CONFIG_DIR, CONFIG_SHA256,
    ARTIFACT_MANIFEST_SHA256, MODEL_SHA256, DATASET_SHA256, SPLIT_SHA256,
    THRESHOLD, FEATURES, VITALS, LABS, require, verify_file, sha256_file,
    load_locked_model, predict_probability, metrics, validate_baseline, json_ready,
)
from app.ml.extreme_invalid_input_testing_v3_1 import load_training_validation

SEED = 42
REPETITIONS = 5
ACTIVATION_LEVELS = (0.25, 0.50, 1.00)
MODES = ("empirical_joint_mask", "independent_marginal_mask")
MIN_STAYS = 100
MIN_CASES_PER_CLASS = 20
SCORE_KEYS = [
    "roc_auc", "average_precision", "f2_score", "recall", "precision",
    "specificity", "brier_score", "log_loss", "balanced_accuracy", "alert_rate",
    "calibration_bias",
]


def score(y, p):
    """Return undefined metrics when a group contains fewer than two classes."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {k: np.nan for k in SCORE_KEYS}
    result = metrics(y, p)
    result["calibration_bias"] = float(np.mean(p-y))
    return {k: float(result[k]) for k in SCORE_KEYS}


def pattern_codes(mask):
    require(mask.ndim == 2 and mask.shape[1] == len(FEATURES), "Wrong missingness shape")
    powers = 2 ** np.arange(len(FEATURES), dtype=np.int64)
    return mask.astype(np.int64) @ powers


def describe_pattern(code):
    names = [name for i, name in enumerate(FEATURES) if int(code) & (1 << i)]
    return "; ".join(names) if names else "none"


def audit_observed_patterns(X_train, X_val, y, p):
    train_mask = X_train.isna().to_numpy()
    val_mask = X_val.isna().to_numpy()
    require(len(train_mask) > 0 and len(val_mask) > 0, "Empty dataset")
    feature_rates = pd.DataFrame({
        "feature": FEATURES,
        "training_missing_count": train_mask.sum(axis=0),
        "training_missing_rate": train_mask.mean(axis=0),
        "validation_missing_count": val_mask.sum(axis=0),
        "validation_missing_rate": val_mask.mean(axis=0),
    })
    feature_rates["validation_minus_training_rate"] = (
        feature_rates["validation_missing_rate"] - feature_rates["training_missing_rate"]
    )

    train_codes, val_codes = pattern_codes(train_mask), pattern_codes(val_mask)
    counts_train = pd.Series(train_codes).value_counts()
    counts_val = pd.Series(val_codes).value_counts()
    all_codes = sorted(set(counts_train.index) | set(counts_val.index))
    rows = []
    for code in all_codes:
        select = val_codes == code
        n = int(select.sum())
        positives = int(y[select].sum())
        eligible = (int(code).bit_count() < len(FEATURES) and n >= MIN_STAYS
                    and min(positives,n-positives) >= MIN_CASES_PER_CLASS)
        rows.append({
            "pattern_code": int(code),
            "missing_features": describe_pattern(code),
            "missing_feature_count": int(int(code).bit_count()),
            "training_stays": int(counts_train.get(code, 0)),
            "training_rate": float(counts_train.get(code, 0) / len(train_codes)),
            "validation_stays": n,
            "validation_rate": n / len(val_codes),
            "validation_mortality_cases": positives,
            "validation_mortality_prevalence": positives/n if n else np.nan,
            "performance_eligible": bool(eligible),
            **(score(y[select], p[select]) if eligible else {k: np.nan for k in SCORE_KEYS}),
        })
    patterns = pd.DataFrame(rows).sort_values(["validation_stays","training_stays"], ascending=False)
    require(int(patterns["training_stays"].sum()) == len(X_train), "Training pattern coverage")
    require(int(patterns["validation_stays"].sum()) == len(X_val), "Validation pattern coverage")

    train_joint = train_mask.astype(np.int64).T @ train_mask.astype(np.int64) / len(train_mask)
    val_joint = val_mask.astype(np.int64).T @ val_mask.astype(np.int64) / len(val_mask)
    training_co = pd.DataFrame(train_joint, index=FEATURES, columns=FEATURES)
    validation_co = pd.DataFrame(val_joint, index=FEATURES, columns=FEATURES)

    # Two disjoint groupings; separate axes, never summed across dimensions.
    counts = val_mask.sum(axis=1)
    has_vital_missing = val_mask[:, [FEATURES.index(c) for c in VITALS]].any(axis=1)
    has_lab_missing = val_mask[:, [FEATURES.index(c) for c in LABS]].any(axis=1)
    count_groups = {
        "0 missing": counts == 0,
        "1 missing": counts == 1,
        "2 missing": counts == 2,
        "3–5 missing": (counts >= 3) & (counts <= 5),
        "6–10 missing": (counts >= 6) & (counts < len(FEATURES)),
        "11 missing": counts == len(FEATURES),
    }
    domain_groups = {
        "complete": ~has_vital_missing & ~has_lab_missing,
        "vitals only missing": has_vital_missing & ~has_lab_missing,
        "labs only missing": ~has_vital_missing & has_lab_missing,
        "both domains missing": has_vital_missing & has_lab_missing & (counts < len(FEATURES)),
        "all features missing": counts == len(FEATURES),
    }
    natural = []
    for dimension, groups in (("missing_count", count_groups), ("missing_domain", domain_groups)):
        require(np.all(np.sum(np.vstack(list(groups.values())),axis=0) == 1),
                f"Overlapping or incomplete groups: {dimension}")
        for label, select in groups.items():
            n = int(select.sum())
            pos = int(y[select].sum())
            # All-missing rows are not suited to patient-specific inference.
            all_missing_group = label in ("11 missing","all features missing")
            eligible = (not all_missing_group and n >= MIN_STAYS and min(pos,n-pos) >= MIN_CASES_PER_CLASS)
            natural.append({
                "dimension": dimension, "subgroup": label, "stays": n,
                "rate": n / len(X_val), "mortality_cases": pos,
                "mortality_prevalence": pos / n if n else np.nan,
                "performance_eligible": bool(eligible),
                **(score(y[select], p[select]) if eligible else {k: np.nan for k in SCORE_KEYS}),
            })

    return feature_rates, patterns, pd.DataFrame(natural), training_co, validation_co


def draw_mask(train_mask, n_rows, mode, activation, replicate):
    """Draw an additional removal mask without using validation values/labels."""
    require(mode in MODES, "Unknown mask mode")
    require(0 <= activation <= 1, "Activation rate outside [0,1]")
    require(len(train_mask) > 0, "No donor patterns")
    rng = np.random.default_rng(SEED + replicate)
    # Paired activation, donor indices and draws shared across severity levels.
    activated = rng.random(n_rows) < activation
    donors = rng.integers(0, len(train_mask), size=n_rows)
    independent = rng.random((n_rows, train_mask.shape[1])) < train_mask.mean(axis=0)
    proposal = train_mask[donors] if mode == "empirical_joint_mask" else independent
    return proposal & activated[:,None], activated


def simulate_one(model, X, y, baseline_p, train_mask, mode, activation, replicate):
    original_mask = X.isna().to_numpy()
    proposal, activated = draw_mask(train_mask, len(X), mode, activation, replicate)
    final_mask = original_mask | proposal
    new_mask = final_mask & ~original_mask
    modified = X.mask(final_mask)
    require(np.array_equal(modified.isna().to_numpy(), final_mask), "Mask mismatch")
    require(not (original_mask & ~final_mask).any(), "Existing missing values restored")
    surviving = ~final_mask
    require(np.array_equal(modified.to_numpy()[surviving], X.to_numpy()[surviving]),
            "Observed value changed")
    affected = new_mask.any(axis=1)
    withheld = final_mask.all(axis=1)
    keep = ~withheld
    # Reuse the verified baseline for unchanged rows, and perform new model
    # inference only for altered rows with at least one observed measurement.
    changed_scored = affected & keep
    p = baseline_p.copy()
    if changed_scored.any():
        p[changed_scored] = predict_probability(model, modified.loc[changed_scored, FEATURES])
    p[withheld] = np.nan
    require(np.isfinite(p[keep]).all() and np.isnan(p[withheld]).all(), "Abstention invariant")

    ys = y[keep]
    ps = p[keep]
    original_ps = baseline_p[keep]
    altered_scores = score(ys, ps)
    matched_scores = score(ys, original_ps)
    diff = ps-original_ps
    before, after = original_ps >= THRESHOLD, ps >= THRESHOLD

    row = {
        "scenario": f"{mode}_{int(100*activation)}pct",
        "mode": mode, "activation_percent": int(100*activation),
        "replicate": replicate+1,
        "activated_stays": int(activated.sum()),
        "activation_rate": float(activated.mean()),
        "affected_stays": int(affected.sum()),
        "new_missing_cells": int(new_mask.sum()),
        "proposed_mask_rate": float(proposal.mean()),
        "missing_cell_rate": float(final_mask.mean()),
        "mean_missing_features": float(final_mask.sum(axis=1).mean()),
        "scored_stays": int(keep.sum()),
        "new_model_inference_stays": int(changed_scored.sum()),
        "withheld_stays": int(withheld.sum()),
        "withheld_mortality_cases": int(y[withheld].sum()),
        "coverage": float(keep.mean()),
        "scored_mortality_cases": int(ys.sum()),
        "scored_mortality_prevalence": float(ys.mean()) if len(ys) else np.nan,
        "classification_flips": int((before != after).sum()),
        "flip_rate_scored": float((before != after).mean()) if len(ys) else np.nan,
        "below_to_above": int((~before & after).sum()),
        "above_to_below": int((before & ~after).sum()),
        "mean_absolute_probability_change": float(np.abs(diff).mean()) if len(diff) else np.nan,
        "p95_absolute_probability_change": float(np.quantile(np.abs(diff),.95)) if len(diff) else np.nan,
        "mean_signed_probability_change": float(diff.mean()) if len(diff) else np.nan,
    }
    require(row["classification_flips"] == row["below_to_above"] + row["above_to_below"],
            "Threshold flip counts inconsistent")
    for key in SCORE_KEYS:
        row[key] = altered_scores[key]
        row[f"matched_baseline_{key}"] = matched_scores[key]
        row[f"delta_{key}"] = altered_scores[key] - matched_scores[key]

    per_feature = []
    for j, feature in enumerate(FEATURES):
        per_feature.append({
            "scenario": row["scenario"], "mode": mode,
            "activation_percent": row["activation_percent"], "replicate": replicate+1,
            "feature": feature, "original_missing_rate": float(original_mask[:,j].mean()),
            "proposed_mask_rate": float(proposal[:,j].mean()),
            "post_mask_missing_rate": float(final_mask[:,j].mean()),
            "new_missing_count": int(new_mask[:,j].sum()),
        })
    return row, per_feature


def run_simulations(model, X_train, X_val, y, baseline_p):
    train_mask = X_train.isna().to_numpy()
    original = X_val.copy(deep=True)
    rows, by_feature = [], []
    print("\nEMPIRICAL AND INDEPENDENT MASKING SIMULATIONS")
    print("=" * 60)
    # Baseline record (zero activation, no new inference).
    baseline, features = simulate_one(model, X_val, y, baseline_p, train_mask,
                                      MODES[0], 0, 0)
    baseline.update(scenario="baseline", mode="none", replicate=0)
    for feature in features:
        feature.update(scenario="baseline",mode="none",replicate=0)
    rows.append(baseline)
    by_feature.extend(features)
    for mode in MODES:
        for level in ACTIVATION_LEVELS:
            for replicate in range(REPETITIONS):
                row, feature_rows = simulate_one(
                    model, X_val, y, baseline_p, train_mask, mode, level, replicate
                )
                rows.append(row)
                by_feature.extend(feature_rows)
            print(f"{mode} | activation {level:.0%}: {REPETITIONS} replications")
    require(X_val.equals(original), "Original validation inputs changed")
    runs = pd.DataFrame(rows)
    features = pd.DataFrame(by_feature)
    require(len(runs) == 1+len(MODES)*len(ACTIVATION_LEVELS)*REPETITIONS,
            "Simulation run count mismatch")
    require(len(features) == len(runs)*len(FEATURES), "Feature audit count mismatch")
    require((runs["scored_stays"] + runs["withheld_stays"] == len(X_val)).all(),
            "Scored/withheld coverage mismatch")
    require(runs.iloc[0]["classification_flips"] == 0, "Unexpected baseline flip")

    keys = ["scenario", "mode", "activation_percent"]
    numeric = [c for c in runs.select_dtypes(include="number").columns
               if c not in ("activation_percent","replicate")]
    grouped = runs.groupby(keys,sort=False,dropna=False)
    summary = pd.concat([grouped.size().rename("repetitions"),
                         grouped[numeric].mean().add_suffix("_mean"),
                         grouped[numeric].std(ddof=1).add_suffix("_sd")],axis=1).reset_index()
    require(len(summary) == 1 + len(MODES)*len(ACTIVATION_LEVELS), "Scenario count mismatch")
    return runs, summary, features


def create_plots(feature_rates, patterns, natural, train_co, summary, output):
    x = np.arange(len(FEATURES))
    fig, ax = plt.subplots(figsize=(12,5.5))
    ax.bar(x-.2,100*feature_rates["training_missing_rate"],.4,label="Training")
    ax.bar(x+.2,100*feature_rates["validation_missing_rate"],.4,label="Validation")
    ax.set_xticks(x,FEATURES,rotation=45,ha="right")
    ax.set_ylabel("Missing feature values (%)")
    ax.set_title("Observed missingness by feature")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"observed_feature_missingness.png",dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(100*train_co.to_numpy(),vmin=0,vmax=100,cmap="Blues")
    ax.set_xticks(x,FEATURES,rotation=45,ha="right")
    ax.set_yticks(x,FEATURES)
    fig.colorbar(im,ax=ax,label="Stays with both features missing (%)")
    ax.set_title("Training missingness co-occurrence")
    fig.tight_layout()
    fig.savefig(output/"training_missingness_cooccurrence.png",dpi=180)
    plt.close(fig)

    top = patterns.head(10).copy()
    labels = [s.replace("_mean","").replace("heart_rate","HR") for s in top["missing_features"]]
    fig, ax = plt.subplots(figsize=(12,max(4,len(top)*.65)))
    ax.barh(np.arange(len(top))-.19,100*top["training_rate"],.38,label="Training")
    ax.barh(np.arange(len(top))+.19,100*top["validation_rate"],.38,label="Validation")
    ax.set_yticks(np.arange(len(top)),labels)
    ax.invert_yaxis()
    ax.set_xlabel("Stays (%)")
    ax.set_title("Most common validation missingness patterns")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"top_missingness_patterns.png",dpi=180)
    plt.close(fig)

    group = natural[natural["dimension"]=="missing_count"]
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    x2=np.arange(len(group))
    axes[0].bar(x2,group["stays"],color="#64748b")
    axes[0].set_ylabel("Validation stays")
    axes[1].bar(x2-.19,group["roc_auc"],.38,label="ROC-AUC",color="#2563eb")
    axes[1].bar(x2+.19,group["f2_score"],.38,label="F2",color="#059669")
    axes[1].set_ylim(0,1)
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x2,group["subgroup"],rotation=35,ha="right")
    fig.suptitle("Natural missingness count: cohort composition and performance")
    fig.tight_layout()
    fig.savefig(output/"natural_missingness_performance.png",dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(15,4.8))
    colors={"empirical_joint_mask":"#2563eb","independent_marginal_mask":"#d97706"}
    captions={"empirical_joint_mask":"Training donor mask","independent_marginal_mask":"Independent marginals"}
    for ax,key,label,scale in [
        (axes[0],"delta_roc_auc","ROC-AUC change vs matched baseline",1),
        (axes[1],"flip_rate_scored","Classification flips (% scored)",100),
        (axes[2],"coverage","Prediction coverage (%)",100),
    ]:
        for mode in MODES:
            data=summary[summary["mode"]==mode].sort_values("activation_percent")
            ax.errorbar(data["activation_percent"],scale*data[f"{key}_mean"],
                        yerr=scale*data[f"{key}_sd"],marker="o",capsize=3,
                        color=colors[mode],label=captions[mode])
        ax.set_xlabel("Stays selected for additional masking (%)")
        ax.set_title(label,fontsize=10)
        ax.set_xticks([25,50,100])
        ax.grid(alpha=.2)
    axes[0].axhline(0,color="gray",ls="--")
    axes[0].legend(fontsize=8)
    fig.suptitle("Simulated additional missingness: mean ± replicate SD")
    fig.tight_layout()
    fig.savefig(output/"simulated_missingness_stress.png",dpi=180)
    plt.close(fig)


def main():
    print("\nMIMIC-IV V3.1 REALISTIC MISSINGNESS PATTERN ANALYSIS")
    print("=" * 60)
    config, model, model_path = load_locked_model()
    X_train, X_val, y = load_training_validation()
    # Reproduce locked offline baseline. Phase 9.5.3 found zero natural
    # all-missing records; fail if that verified condition changes.
    require(not X_val.isna().all(axis=1).any(), "Unexpected all-missing natural validation records")
    baseline_p = predict_probability(model,X_val)
    baseline_metrics = metrics(y,baseline_p)
    baseline_check = validate_baseline(y,baseline_p,baseline_metrics)
    feature_rates, patterns, natural, train_co, val_co = audit_observed_patterns(
        X_train,X_val,y,baseline_p
    )

    print("\nOBSERVED MISSINGNESS BY FEATURE")
    print(feature_rates.round(4).to_string(index=False))
    print(f"Unique training patterns: {(patterns['training_stays']>0).sum()}")
    print(f"Unique validation patterns: {(patterns['validation_stays']>0).sum()}")
    print("\nTOP 10 VALIDATION PATTERNS")
    print(patterns.head(10)[["missing_features","training_stays","validation_stays",
                            "validation_mortality_prevalence","roc_auc","f2_score"]]
          .round(4).to_string(index=False,na_rep="N/A"))
    print("\nNATURAL MISSINGNESS PERFORMANCE")
    print(natural[["dimension","subgroup","stays","mortality_cases","mortality_prevalence",
                   "performance_eligible","roc_auc","average_precision","recall",
                   "f2_score","brier_score"]].round(4).to_string(index=False,na_rep="N/A"))

    runs, summary, features = run_simulations(model,X_train,X_val,y,baseline_p)
    print("\nSIMULATED MISSINGNESS SUMMARY")
    print("="*60)
    print(summary[["scenario","repetitions","missing_cell_rate_mean","coverage_mean",
                   "withheld_stays_mean","withheld_mortality_cases_mean","roc_auc_mean",
                   "matched_baseline_roc_auc_mean","delta_roc_auc_mean","f2_score_mean",
                   "flip_rate_scored_mean","mean_absolute_probability_change_mean"]]
          .round(4).to_string(index=False,na_rep="N/A"))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    output=EXPERIMENT_DIR/"robustness"/"realistic_missingness"/run_id
    output.mkdir(parents=True,exist_ok=False)
    feature_rates.to_csv(output/"observed_feature_missingness.csv",index=False)
    patterns.to_csv(output/"observed_missingness_patterns.csv",index=False)
    natural.to_csv(output/"natural_missingness_performance.csv",index=False)
    train_co.to_csv(output/"training_missingness_cooccurrence.csv")
    val_co.to_csv(output/"validation_missingness_cooccurrence.csv")
    runs.to_csv(output/"simulated_missingness_runs.csv",index=False)
    summary.to_csv(output/"simulated_missingness_summary.csv",index=False)
    features.to_csv(output/"simulated_missingness_by_feature.csv",index=False)
    create_plots(feature_rates,patterns,natural,train_co,summary,output)

    verify_file(model_path,MODEL_SHA256)
    verify_file(CONFIG_DIR/"final_model_config.json",CONFIG_SHA256)
    verify_file(CONFIG_DIR/"artifact_manifest.json",ARTIFACT_MANIFEST_SHA256)
    hashes={f.name:sha256_file(f) for f in sorted(output.iterdir()) if f.is_file()}
    md={
        "evaluation_status":"completed","phase":"9.5.5","run_id":run_id,
        "generated_at":datetime.now(timezone.utc).isoformat(),"experiment_id":EXPERIMENT_ID,
        "model_version":config["model_version"],"model_sha256":MODEL_SHA256,
        "configuration_sha256":CONFIG_SHA256,"artifact_manifest_sha256":ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256":DATASET_SHA256,"split_manifest_sha256":SPLIT_SHA256,
        "source_code_sha256":sha256_file(Path(__file__)),
        "threshold":THRESHOLD,"threshold_rule":"probability >= threshold",
        "probability_method":"uncalibrated","evaluation_split":"validation",
        "training_mask_donors":len(X_train),"validation_stays":len(X_val),
        "mortality_cases":int(y.sum()),
        "unique_training_patterns":int((patterns["training_stays"]>0).sum()),
        "unique_validation_patterns":int((patterns["validation_stays"]>0).sum()),
        "natural_partial_missingness_stays":int(X_val.isna().any(axis=1).sum()),
        "natural_all_missing_stays":int(X_val.isna().all(axis=1).sum()),
        "simulated_modes":list(MODES),"activation_levels":list(ACTIVATION_LEVELS),
        "random_seed":SEED,"repetitions_per_scenario":REPETITIONS,
        "scenario_count":len(summary),"total_evaluations":len(runs),
        "minimum_natural_group_support":{"stays":MIN_STAYS,"each_outcome_class":MIN_CASES_PER_CLASS},
        "all_missing_simulated_rows_withheld":True,
        "matched_baseline_only_on_scored_rows":True,
        "baseline_verification":baseline_check,"baseline_metrics":json_ready(baseline_metrics),
        "execution_constraints":{
            "model_retrained":False,"preprocessor_refitted":False,"threshold_changed":False,
            "probability_recalibrated":False,"test_set_predictions_performed":False,
            "existing_agentic_system_modified":False,"patient_level_outputs_saved":False,
        },
        "limitations":[
            "Donor masks sampled at stay level describe observed training co-missingness, not causal measurement mechanisms.",
            "Activation is the probability a stay receives an additional mask, not the percent of feature values erased.",
            "Union with natural validation missingness increases total missingness and changes joint distributions.",
            "Independent masks match training feature marginal probabilities in expectation only.",
            "Natural subgroup performance is descriptive and affected by case mix and outcome prevalence.",
            "Replicate SD reflects mask-draw variability, not patient sampling confidence intervals.",
            "Model metrics on simulated scenarios exclude all-missing withheld records; compare matched baseline and coverage.",
            "Internal validation-only audit; no evidence of clinical safety or deployment readiness."
        ],
        "artifact_sha256":hashes,
    }
    path=output/"realistic_missingness_metadata.json"
    path.write_text(json.dumps(md,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"realistic_missingness_metadata.sha256").write_text(sha256_file(path)+"\n",encoding="ascii")
    print("\n"+"="*60)
    print("REALISTIC MISSINGNESS PATTERN ANALYSIS COMPLETED")
    print(f"Scenarios: {len(summary)} | Total evaluations: {len(runs)}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {sha256_file(path)}")
    print("Model, threshold and agents unchanged. No test-set predictions performed.")
    print("Research use only.")


if __name__=="__main__":
    main()
