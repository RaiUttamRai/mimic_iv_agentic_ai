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
    THRESHOLD, FEATURES, require, verify_file, sha256_file, load_locked_model,
    load_validation_data, predict_probability, metrics, validate_baseline, json_ready,
)
from app.ml.measurement_noise_robustness_v3_1 import perturb_features, RANDOM_SEED

SEED = 42
ABS_TOL = 1e-10
NOISE_LEVELS = (0.01, 0.02, 0.05)
NOISE_REPS = 10
FEATURE_NOISE = 0.02
FEATURE_REPS = 5
MARGIN_EDGES = (0.01, 0.025, 0.05)
MARGIN_LABELS = ("0–1 pp", ">1–2.5 pp", ">2.5–5 pp", ">5 pp")
GROUPS = {
    "heart_rate_triplet": ["heart_rate_mean", "heart_rate_min", "heart_rate_max"],
    **{f:[f] for f in FEATURES if not f.startswith("heart_rate_")},
}
SCORE_KEYS = ("roc_auc","average_precision","f2_score","recall","precision",
              "specificity","brier_score","log_loss","alert_rate","balanced_accuracy")


def repeatability_row(name, baseline, p):
    diff = np.abs(p-baseline)
    a, b = baseline >= THRESHOLD, p >= THRESHOLD
    flips = a != b
    boundary = (np.abs(baseline-THRESHOLD) <= ABS_TOL) | (np.abs(p-THRESHOLD) <= ABS_TOL)
    row = {
        "scenario":name,"stays":len(p),
        "exact_probability_matches":int((p==baseline).sum()),
        "matches_within_tolerance":int((diff<=ABS_TOL).sum()),
        "max_absolute_difference":float(diff.max()),
        "mean_absolute_difference":float(diff.mean()),
        "classification_flips":int(flips.sum()),
        "near_boundary_flips":int((flips & boundary).sum()),
        "non_boundary_flips":int((flips & ~boundary).sum()),
        "probability_repeatability_passed":bool((diff<=ABS_TOL).all()),
        "non_boundary_classification_passed":bool(not (flips & ~boundary).any()),
    }
    return row


def run_repeatability(model, X, baseline):
    print("\nCOMPUTATIONAL REPEATABILITY AUDIT")
    print("="*60)
    checks=[]
    for rep in range(2):
        p=predict_probability(model,X)
        checks.append(repeatability_row(f"full_batch_repeat_{rep+1}",baseline,p))
    perm=np.random.default_rng(SEED).permutation(len(X))
    shuffled=predict_probability(model,X.iloc[perm])
    restored=np.empty_like(baseline)
    restored[perm]=shuffled
    checks.append(repeatability_row("shuffled_rows_restored",baseline,restored))
    for chunk_size in (512,2048):
        p=np.concatenate([predict_probability(model,X.iloc[i:i+chunk_size])
                          for i in range(0,len(X),chunk_size)])
        checks.append(repeatability_row(f"chunk_size_{chunk_size}",baseline,p))
    df=pd.DataFrame(checks)
    print(df[["scenario","exact_probability_matches","matches_within_tolerance",
              "max_absolute_difference","classification_flips","non_boundary_flips"]]
          .to_string(index=False))
    require(df["probability_repeatability_passed"].all(),"Repeated predictions differ beyond tolerance")
    require(df["non_boundary_classification_passed"].all(),"Unexpected non-boundary classification flip")
    return df


def score_perturbed(model,X,noisy,baseline):
    """Only recompute changed rows; exact unchanged rows use verified scores."""
    require(noisy.isna().equals(X.isna()),"Missingness changed")
    equality=(noisy==X)|(noisy.isna()&X.isna())
    changed=~equality.all(axis=1).to_numpy()
    p=baseline.copy()
    if changed.any():
        p[changed]=predict_probability(model,noisy.loc[changed,FEATURES])
    return p,int(changed.sum())


def perturbation_row(y,p,baseline,baseline_metrics,changed,replicate,
                     level,group,diagnostics=None):
    delta=p-baseline
    before,after=baseline>=THRESHOLD,p>=THRESHOLD
    flips=before!=after
    result=metrics(y,p)
    row={
        "scenario":f"{group}_{100*level:g}pct",
        "feature_group":group,"noise_percent":100*level,"replicate":replicate+1,
        "affected_stays":changed,
        "classification_flips":int(flips.sum()),
        "flip_rate":float(flips.mean()),
        "below_to_above":int((~before&after).sum()),
        "above_to_below":int((before&~after).sum()),
        "mean_signed_probability_change":float(delta.mean()),
        "mean_absolute_probability_change":float(np.abs(delta).mean()),
        "p95_absolute_probability_change":float(np.quantile(np.abs(delta),.95)),
        "max_absolute_probability_change":float(np.abs(delta).max()),
        "calibration_bias":float((p-y).mean()),
    }
    if diagnostics:
        row["spo2_capped_cells"]=int(diagnostics["spo2_capped_cells"])
    require(row["classification_flips"]==row["below_to_above"]+row["above_to_below"],
            "Flip count mismatch")
    for key in SCORE_KEYS:
        row[key]=float(result[key])
        row[f"delta_{key}"]=float(result[key]-baseline_metrics[key])
    return row


def summarize_replicates(df):
    keys=["scenario","feature_group","noise_percent"]
    numeric=[c for c in df.select_dtypes(include="number").columns
             if c not in ("noise_percent","replicate")]
    grouped=df.groupby(keys,sort=False,dropna=False)
    return pd.concat([
        grouped.size().rename("repetitions"),
        grouped[numeric].mean().add_suffix("_mean"),
        grouped[numeric].std(ddof=1).add_suffix("_sd"),
    ],axis=1).reset_index()


def margin_labels(probabilities):
    distance=np.abs(probabilities-THRESHOLD)
    return np.select(
        [distance<=MARGIN_EDGES[0],distance<=MARGIN_EDGES[1],distance<=MARGIN_EDGES[2]],
        MARGIN_LABELS[:3],default=MARGIN_LABELS[3]
    )


def aggregate_stability(X,y,baseline,stack,level):
    """Summarize per-stay perturbation behavior without exporting rows."""
    require(stack.ndim==2 and stack.shape[1]==len(y),"Prediction stack mismatch")
    require(np.isfinite(stack).all(),"Invalid perturbation probabilities")
    original=baseline>=THRESHOLD
    cls=stack>=THRESHOLD
    flips=cls!=original[None,:]
    flip_fraction=flips.mean(axis=0)
    any_flip=flips.any(axis=0)
    mixed=(cls.any(axis=0)&~cls.all(axis=0))
    all_flip=flips.all(axis=0)
    probability_range=np.ptp(stack,axis=0)
    probability_sd=stack.std(axis=0,ddof=1)
    mean_abs_difference=np.abs(stack-baseline[None,:]).mean(axis=0)
    margins=margin_labels(baseline)
    complete=~X.isna().any(axis=1).to_numpy()
    groupings={
        "overall":{"All validation stays":np.ones(len(y),dtype=bool)},
        "threshold_margin":{label:margins==label for label in MARGIN_LABELS},
        "baseline_class":{"Below threshold":~original,"At or above threshold":original},
        "natural_missingness":{"Complete":complete,"Incomplete":~complete},
    }
    rows=[]
    for dimension,groups in groupings.items():
        require(np.all(np.sum(np.vstack(list(groups.values())),axis=0)==1),
                f"Group overlap or incomplete coverage: {dimension}")
        for name,select in groups.items():
            n=int(select.sum())
            def avg(a):
                return float(a[select].mean()) if n else np.nan
            rows.append({
                "noise_percent":100*level,"repetitions":stack.shape[0],
                "dimension":dimension,"subgroup":name,"stays":n,
                "mortality_cases":int(y[select].sum()),
                "mortality_prevalence":avg(y),
                "baseline_positive_rate":avg(original),
                "mean_baseline_probability":avg(baseline),
                "mean_distance_to_threshold":avg(np.abs(baseline-THRESHOLD)),
                "any_flip_stays":int(any_flip[select].sum()),
                "any_flip_rate":avg(any_flip),
                "mixed_class_rate":avg(mixed),
                "all_draws_flip_rate":avg(all_flip),
                "mean_flip_frequency":avg(flip_fraction),
                "majority_flip_rate":avg(flip_fraction>.5),
                "mean_probability_range":avg(probability_range),
                "p95_probability_range":float(np.quantile(probability_range[select],.95)) if n else np.nan,
                "mean_probability_sd":avg(probability_sd),
                "mean_absolute_probability_change":avg(mean_abs_difference),
            })
    return pd.DataFrame(rows)


def run_small_noise(model,X,y,baseline):
    baseline_metrics=metrics(y,baseline)
    rows,aggregates=[],[]
    original=X.copy(deep=True)
    print("\nREPEATED SMALL PERTURBATIONS")
    print("="*60)
    for level in NOISE_LEVELS:
        stack=[]
        for rep in range(NOISE_REPS):
            noisy,diagnostics=perturb_features(X,"all_features",level,"random_uniform",rep)
            p,changed=score_perturbed(model,X,noisy,baseline)
            rows.append(perturbation_row(y,p,baseline,baseline_metrics,changed,rep,
                                         level,"all_features",diagnostics))
            stack.append(p)
        aggregates.append(aggregate_stability(X,y,baseline,np.stack(stack),level))
        print(f"Maximum relative noise {level:.0%}: {NOISE_REPS} draws completed")
    require(X.equals(original),"Original validation data changed")
    df=pd.DataFrame(rows)
    aggregate=pd.concat(aggregates,ignore_index=True)
    require(len(df)==len(NOISE_LEVELS)*NOISE_REPS,"Wrong small-noise run count")
    return df,summarize_replicates(df),aggregate


def run_feature_diagnostics(model,X,y,baseline):
    """Paired, one-feature/group-at-a-time small noise at 2%."""
    baseline_metrics=metrics(y,baseline)
    # All groups reuse identical underlying draws; heart summaries share
    # their multiplier, and SpO2 uses the prior phase's 100% upper cap.
    draws=[perturb_features(X,"all_features",FEATURE_NOISE,"random_uniform",r)[0]
           for r in range(FEATURE_REPS)]
    rows=[]
    print("\nINDIVIDUAL MEASUREMENT SENSITIVITY")
    print("="*60)
    for group,columns in GROUPS.items():
        for rep,draw in enumerate(draws):
            noisy=X.copy(deep=True)
            noisy.loc[:,columns]=draw.loc[:,columns].to_numpy()
            untouched=[c for c in FEATURES if c not in columns]
            require(noisy[untouched].equals(X[untouched]),"Untargeted feature changed")
            p,changed=score_perturbed(model,X,noisy,baseline)
            rows.append(perturbation_row(y,p,baseline,baseline_metrics,changed,rep,
                                         FEATURE_NOISE,group))
        print(f"{group}: {FEATURE_REPS} draws completed")
    df=pd.DataFrame(rows)
    require(len(df)==len(GROUPS)*FEATURE_REPS,"Wrong single-feature run count")
    return df,summarize_replicates(df)


def create_plots(small,aggregate,features,output):
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,key,label,scale in [
        (axes[0],"flip_rate","Threshold classification flips (%)",100),
        (axes[1],"mean_absolute_probability_change","Mean absolute probability change (pp)",100),
    ]:
        ax.errorbar(small["noise_percent"],scale*small[f"{key}_mean"],
                    yerr=scale*small[f"{key}_sd"],marker="o",capsize=4,color="#2563eb")
        ax.set_xticks([1,2,5])
        ax.set_xlabel("Maximum relative perturbation (%)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    fig.suptitle("Small-perturbation stability: mean ± draw SD")
    fig.tight_layout()
    fig.savefig(output/"small_noise_stability.png",dpi=180)
    plt.close(fig)

    margin=aggregate[aggregate["dimension"]=="threshold_margin"]
    x=np.arange(len(MARGIN_LABELS))
    fig,ax=plt.subplots(figsize=(10,5.5))
    width=.24
    for i,level in enumerate(NOISE_LEVELS):
        rows=margin[margin["noise_percent"]==100*level].set_index("subgroup").reindex(MARGIN_LABELS)
        ax.bar(x+(i-1)*width,100*rows["any_flip_rate"],width,label=f"±{100*level:g}%")
    ax.set_xticks(x,MARGIN_LABELS)
    ax.set_ylabel("Stays flipping at least once (%)")
    ax.set_xlabel("Absolute distance from locked threshold (percentage points)")
    ax.set_ylim(0,100)
    ax.legend()
    ax.set_title("Threshold proximity and repeated-perturbation instability")
    fig.tight_layout()
    fig.savefig(output/"threshold_margin_stability.png",dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5.5))
    for level in NOISE_LEVELS:
        rows=margin[margin["noise_percent"]==100*level].set_index("subgroup").reindex(MARGIN_LABELS)
        ax.plot(x,100*rows["mean_probability_range"],marker="o",label=f"±{100*level:g}%")
    ax.set_xticks(x,MARGIN_LABELS)
    ax.set_ylabel("Mean per-stay probability range across draws (pp)")
    ax.set_xlabel("Absolute distance from locked threshold (pp)")
    ax.set_title("Prediction spread across small perturbation draws")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/"threshold_margin_probability_spread.png",dpi=180)
    plt.close(fig)

    ordered=features.sort_values("flip_rate_mean",ascending=True)
    labels=ordered["feature_group"].str.replace("_"," ",regex=False)
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
    axes[0].barh(labels,100*ordered["flip_rate_mean"],
                 xerr=100*ordered["flip_rate_sd"],color="#2563eb",capsize=3)
    axes[0].set_xlabel("Classification flips (%)")
    axes[1].barh(labels,100*ordered["mean_absolute_probability_change_mean"],
                 xerr=100*ordered["mean_absolute_probability_change_sd"],color="#d97706",capsize=3)
    axes[1].set_xlabel("Mean absolute probability change (pp)")
    fig.suptitle("One measurement at a time: ±2% noise (mean ± draw SD)")
    fig.tight_layout()
    fig.savefig(output/"single_measurement_sensitivity.png",dpi=180)
    plt.close(fig)


def main():
    print("\nMIMIC-IV V3.1 PREDICTION STABILITY ANALYSIS")
    print("="*60)
    config,model,model_path=load_locked_model()
    X,y=load_validation_data()
    require(not X.isna().all(axis=1).any(),"Unexpected all-missing validation record")
    require(X["spo2_mean"].dropna().between(0,100).all(),"SpO2 unit/domain mismatch")
    original=X.copy(deep=True)
    baseline=predict_probability(model,X)
    baseline_metrics=metrics(y,baseline)
    baseline_check=validate_baseline(y,baseline,baseline_metrics)
    repeatability=run_repeatability(model,X,baseline)
    small_runs,small_summary,aggregate=run_small_noise(model,X,y,baseline)
    feature_runs,feature_summary=run_feature_diagnostics(model,X,y,baseline)
    require(X.equals(original),"Validation input mutation")

    print("\nSMALL PERTURBATION SUMMARY")
    print(small_summary[["noise_percent","repetitions","roc_auc_mean","f2_score_mean",
                         "recall_mean","brier_score_mean","flip_rate_mean",
                         "mean_absolute_probability_change_mean"]].round(5).to_string(index=False))
    print("\nTHRESHOLD PROXIMITY STABILITY")
    print(aggregate[aggregate["dimension"]=="threshold_margin"][
        ["noise_percent","subgroup","stays","any_flip_rate","mixed_class_rate",
         "mean_flip_frequency","mean_probability_range","p95_probability_range"]]
        .round(5).to_string(index=False,na_rep="N/A"))
    print("\nINDIVIDUAL MEASUREMENT SENSITIVITY")
    print(feature_summary[["feature_group","noise_percent","roc_auc_mean","f2_score_mean",
                            "flip_rate_mean","mean_absolute_probability_change_mean"]]
          .sort_values("flip_rate_mean",ascending=False).round(5).to_string(index=False))

    run_id=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    output=EXPERIMENT_DIR/"robustness"/"prediction_stability"/run_id
    output.mkdir(parents=True,exist_ok=False)
    repeatability.to_csv(output/"computational_repeatability.csv",index=False)
    small_runs.to_csv(output/"small_noise_runs.csv",index=False)
    small_summary.to_csv(output/"small_noise_summary.csv",index=False)
    aggregate.to_csv(output/"threshold_and_missingness_stability.csv",index=False)
    feature_runs.to_csv(output/"single_measurement_runs.csv",index=False)
    feature_summary.to_csv(output/"single_measurement_summary.csv",index=False)
    create_plots(small_summary,aggregate,feature_summary,output)
    verify_file(model_path,MODEL_SHA256)
    verify_file(CONFIG_DIR/"final_model_config.json",CONFIG_SHA256)
    verify_file(CONFIG_DIR/"artifact_manifest.json",ARTIFACT_MANIFEST_SHA256)
    hashes={f.name:sha256_file(f) for f in sorted(output.iterdir()) if f.is_file()}

    md={
        "evaluation_status":"completed","phase":"9.5.6","run_id":run_id,
        "generated_at":datetime.now(timezone.utc).isoformat(),"experiment_id":EXPERIMENT_ID,
        "model_version":config["model_version"],"model_sha256":MODEL_SHA256,
        "configuration_sha256":CONFIG_SHA256,"artifact_manifest_sha256":ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256":DATASET_SHA256,"split_manifest_sha256":SPLIT_SHA256,
        "source_code_sha256":sha256_file(Path(__file__)),
        "dependency_source_sha256":{
            name:sha256_file(Path(__file__).with_name(name)) for name in (
                "missing_feature_robustness_v3_1.py", "measurement_noise_robustness_v3_1.py")
        },
        "threshold":THRESHOLD,"threshold_rule":"probability >= threshold",
        "probability_method":"uncalibrated","evaluation_split":"validation",
        "validation_stays":len(X),"validation_patients":8157,"mortality_cases":int(y.sum()),
        "computational_repeatability_checks":len(repeatability),
        "all_computational_checks_passed":bool(repeatability["probability_repeatability_passed"].all()
            and repeatability["non_boundary_classification_passed"].all()),
        "computational_tolerance":ABS_TOL,
        "maximum_repeatability_difference":float(repeatability["max_absolute_difference"].max()),
        "threshold_boundary_flips_across_repeatability_checks":int(repeatability["near_boundary_flips"].sum()),
        "row_shuffle_seed":SEED,"perturbation_seed_base":RANDOM_SEED,
        "noise_levels":list(NOISE_LEVELS),"noise_repetitions":NOISE_REPS,
        "single_measurement_noise_level":FEATURE_NOISE,"single_measurement_repetitions":FEATURE_REPS,
        "single_measurement_groups":GROUPS,
        "small_noise_runs":len(small_runs),"single_measurement_runs":len(feature_runs),
        "margin_edges_probability_units":list(MARGIN_EDGES),
        "margin_labels":list(MARGIN_LABELS),
        "baseline_verification":baseline_check,"baseline_metrics":json_ready(baseline_metrics),
        "execution_constraints":{
            "model_retrained":False,"preprocessor_refitted":False,"threshold_changed":False,
            "probability_recalibrated":False,"test_set_predictions_performed":False,
            "existing_agentic_system_modified":False,"patient_level_outputs_saved":False,
        },
        "limitations":[
            "Computational tolerance permits minute floating-point differences; actual threshold comparison remains unrounded.",
            "Classification flips on exact-input repeats are allowed only within numerical threshold tolerance.",
            "Perturbations are bounded hypothetical relative changes to aggregated inputs, not verified medical measurement error distributions.",
            "Probability spread and any-flip rate depend on the perturbation design and number of draws; not individual predictive confidence intervals.",
            "Threshold margins are descriptive research strata, not a validated abstention or care policy.",
            "Original natural missingness is preserved; SpO2 upper-capped at 100%, and heart-rate summaries share a multiplier.",
            "Single-measurement sensitivity does not establish causal feature importance.",
            "Internal validation only; no clinical deployment claim."
        ],
        "artifact_sha256":hashes,
    }
    path=output/"prediction_stability_metadata.json"
    path.write_text(json.dumps(md,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"prediction_stability_metadata.sha256").write_text(sha256_file(path)+"\n",encoding="ascii")
    print("\n"+"="*60)
    print("PREDICTION STABILITY ANALYSIS COMPLETED")
    print(f"Repeatability checks: {len(repeatability)} | Small-noise runs: {len(small_runs)} | "
          f"Single-measurement runs: {len(feature_runs)}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {sha256_file(path)}")
    print("Model, threshold and agents unchanged. No test-set predictions performed.")
    print("Research use only.")


if __name__=="__main__":
    main()
