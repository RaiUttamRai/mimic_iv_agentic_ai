from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import uuid
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from app.ml.missing_feature_robustness_v3_1 import (
    EXPERIMENT_ID, EXPERIMENT_DIR, CONFIG_DIR, CONFIG_SHA256,
    ARTIFACT_MANIFEST_SHA256, MODEL_SHA256, DATASET_SHA256, SPLIT_SHA256,
    THRESHOLD, FEATURES, require, verify_file, sha256_file, load_locked_model,
    predict_probability, metrics, validate_baseline, json_ready,
)

BOOTSTRAP_REPS = 500
SEED = 42
MIN_STAYS = 100
MIN_PATIENTS = 50
MIN_POSITIVES = 20
MIN_NEGATIVES = 20
MIN_VALID_BOOTSTRAP_FRACTION = 0.90

METRICS = [
    "roc_auc", "average_precision", "brier_score", "calibration_bias",
    "recall", "specificity", "false_positive_rate", "precision", "f2_score",
    "balanced_accuracy", "alert_rate", "mortality_prevalence",
    "mean_predicted_probability",
]
GAP_METRICS = [
    "roc_auc", "average_precision", "brier_score", "calibration_bias",
    "recall", "false_positive_rate", "precision", "f2_score", "alert_rate",
]
DIMENSIONS = [
    "recorded_sex", "age_band", "recorded_race_group",
    "first_icu_unit", "sex_age_intersection",
]

REQUIRED_COLUMNS = {
    "icustays": {"stay_id", "subject_id", "hadm_id", "intime", "first_careunit"},
    "patients": {"subject_id", "gender", "anchor_age", "anchor_year"},
    "admissions": {"subject_id", "hadm_id", "race"},
}


def load_verified_validation():
    from app.ml.train_v3_1 import (
        load_data, load_split_metadata, verify_dataset_integrity,
        load_split_manifest, prepare_saved_splits, validate_splits,
    )
    df = load_data()
    md = load_split_metadata()
    require(verify_dataset_integrity(df, md) == DATASET_SHA256, "Dataset hash mismatch")
    manifest, manifest_hash = load_split_manifest(md)
    require(manifest_hash == SPLIT_SHA256, "Manifest hash mismatch")
    train, val, test = prepare_saved_splits(df, manifest)
    validate_splits(df, train, val, test)
    require(len(df) == 68320, "Dataset size mismatch")
    require((len(train), len(val), len(test)) == (47769, 10186, 10365), "Split sizes mismatch")
    groups = []
    for frame, count in [(train, 38061), (val, 8157), (test, 8157)]:
        require(frame["subject_id"].notna().all(), "Missing subject ID")
        require(frame["subject_id"].nunique() == count, "Patient count mismatch")
        require(frame["stay_id"].is_unique, "Duplicate stay IDs")
        groups.append(set(frame["subject_id"]))
    require(not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]),
            "Patient overlap")
    val = val.reset_index(drop=True).copy()
    require(val["stay_id"].notna().all(), "Missing validation stay IDs")
    for key in ("stay_id", "subject_id"):
        val[key] = pd.to_numeric(val[key], errors="raise").astype("int64")
    X = val[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    require(not np.isinf(X.to_numpy()).any(), "Infinite input")
    y = pd.to_numeric(val["mortality_target"], errors="raise").to_numpy()
    require(np.isin(y, [0, 1]).all() and int(y.sum()) == 1091, "Target validation failed")
    return val, X, y.astype(int)


def fetch_demographics(stay_ids):
    """Fetch only metadata for the validation ICU stays."""
    from sqlalchemy import text
    from app.database import engine

    schema_query = text("""
        SELECT table_name, column_name
        FROM information_schema.columns
        WHERE table_schema = 'mimic'
          AND table_name IN ('icustays', 'patients', 'admissions')
    """)
    query = text("""
        SELECT
            i.stay_id::bigint AS stay_id,
            i.subject_id::bigint AS metadata_subject_id,
            i.intime,
            i.first_careunit,
            p.gender AS recorded_gender,
            p.anchor_age,
            p.anchor_year,
            a.race AS recorded_race,
            (p.subject_id IS NOT NULL) AS patient_matched,
            (a.hadm_id IS NOT NULL) AS admission_matched
        FROM mimic.icustays i
        LEFT JOIN mimic.patients p
          ON p.subject_id::text = i.subject_id::text
        LEFT JOIN mimic.admissions a
          ON a.hadm_id::text = i.hadm_id::text
         AND a.subject_id::text = i.subject_id::text
        WHERE i.stay_id = ANY(CAST(:stay_ids AS bigint[]))
        ORDER BY i.stay_id
    """)
    with engine.connect() as connection:
        schema = pd.read_sql(schema_query, connection)
        for table, required in REQUIRED_COLUMNS.items():
            present = set(schema.loc[schema["table_name"] == table, "column_name"])
            missing = required - present
            require(not missing, f"Missing local mimic.{table} columns: {sorted(missing)}")
        frame = pd.read_sql(query, connection,
                            params={"stay_ids": [int(s) for s in stay_ids]})
    return frame


def align_metadata(val, meta):
    require(meta["stay_id"].notna().all(), "Metadata missing stay ID")
    require(meta["stay_id"].is_unique, "Duplicate demographic join rows; check source table keys")
    require(set(meta["stay_id"]) == set(val["stay_id"]), "ICU metadata coverage mismatch")
    # Merge on exactly one stay and validate patient identity; preserve original order.
    out = val[["stay_id", "subject_id"]].merge(
        meta, on="stay_id", how="left", sort=False, validate="one_to_one"
    )
    require(np.array_equal(out["stay_id"], val["stay_id"]), "Validation order mismatch")
    require((out["metadata_subject_id"] == out["subject_id"]).all(), "Patient identifier mismatch")
    return out


def normalized_label(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().upper().split())


def group_sex(value):
    value = normalized_label(value)
    if value in {"F", "FEMALE"}:
        return "Female recorded"
    if value in {"M", "MALE"}:
        return "Male recorded"
    if value in {"", "UNKNOWN", "UNABLE TO OBTAIN", "U", "NOT SPECIFIED", "N/A"}:
        return "Unknown"
    return "Other recorded"


def group_race(value):
    """Transparent broad mapping of EHR categories; no identity inference."""
    value = normalized_label(value)
    if (not value or value in {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER",
                               "NOT SPECIFIED", "NOT AVAILABLE", "N/A", "UNSPECIFIED"}
            or "DECLINED" in value or "UNABLE TO OBTAIN" in value or "UNKNOWN" in value):
        return "Unknown"
    if value.startswith("WHITE"):
        return "White"
    if value.startswith("BLACK"):
        return "Black"
    if value.startswith("ASIAN"):
        return "Asian"
    if value.startswith("HISPANIC") or value.startswith("LATINO"):
        return "Hispanic/Latino"
    if value.startswith("AMERICAN INDIAN") or value.startswith("ALASKA NATIVE"):
        return "American Indian/Alaska Native"
    if value.startswith("NATIVE HAWAIIAN") or value.startswith("PACIFIC ISLANDER"):
        return "Native Hawaiian/Pacific Islander"
    if value.startswith("MULTIPLE"):
        return "Multiple recorded"
    return "Other recorded"


def group_age(age):
    if pd.isna(age) or not np.isfinite(age) or age < 0:
        return "Unknown"
    if age < 18:
        return "Under 18"
    if age < 45:
        return "18–44"
    if age < 65:
        return "45–64"
    if age < 80:
        return "65–79"
    return "80+"


def make_subgroups(meta):
    groups = pd.DataFrame(index=meta.index)
    groups["recorded_sex"] = meta["recorded_gender"].map(group_sex)
    anchor_age = pd.to_numeric(meta["anchor_age"], errors="coerce")
    anchor_year = pd.to_numeric(meta["anchor_year"], errors="coerce")
    # Use shifted ICU year, not a fabricated exact date of birth.
    # Extract year from text to also handle shifted dates outside datetime64 range.
    year = pd.to_numeric(meta["intime"].astype("string").str.extract(r"^(\d{4})", expand=False),
                         errors="coerce")
    age = anchor_age + year - anchor_year
    # Top-coded ages are approximate; wide age bands avoid exact elderly age claims.
    groups["age_band"] = age.map(group_age)
    groups["recorded_race_group"] = meta["recorded_race"].map(group_race)
    groups["first_icu_unit"] = meta["first_careunit"].map(
        lambda x: str(x).strip() if not pd.isna(x) and str(x).strip() else "Unknown"
    )
    groups["sex_age_intersection"] = [
        f"{sex} | {band}" if sex != "Unknown" and band != "Unknown" else "Unknown"
        for sex, band in zip(groups["recorded_sex"], groups["age_band"])
    ]
    require(groups.notna().all().all(), "Subgroup labels contain null")
    raw = meta["recorded_race"].map(normalized_label).replace("", "(missing)")
    mapping = pd.DataFrame({"source_category": raw, "mapped_group": groups["recorded_race_group"]})
    mapping = mapping.groupby(["source_category", "mapped_group"], sort=True).size().rename("stays").reset_index()
    return groups, mapping


def ratio(num, den):
    return float(num / den) if den > 0 else np.nan


def weighted_metrics(y, p, w=None):
    """Stay-level metrics, weighted by sampled patient multiplicities."""
    if w is None:
        w = np.ones(len(y), dtype=float)
    w = np.asarray(w, dtype=float)
    present = w > 0
    y, p, w = y[present], p[present], w[present]
    if not len(y):
        return {name: np.nan for name in METRICS}
    cls = p >= THRESHOLD
    pos = float(w[y == 1].sum())
    neg = float(w[y == 0].sum())
    tp = float(w[(y == 1) & cls].sum())
    fp = float(w[(y == 0) & cls].sum())
    fn, tn = pos - tp, neg - fp
    auc = ap = np.nan
    if pos > 0 and neg > 0:
        auc = float(roc_auc_score(y, p, sample_weight=w))
        ap = float(average_precision_score(y, p, sample_weight=w))
    recall, spec = ratio(tp, pos), ratio(tn, neg)
    return {
        "roc_auc": auc,
        "average_precision": ap,
        "brier_score": float(np.average((p-y)**2, weights=w)),
        "calibration_bias": float(np.average(p-y, weights=w)),
        "recall": recall,
        "specificity": spec,
        "false_positive_rate": ratio(fp, neg),
        "precision": ratio(tp, tp+fp),
        "f2_score": ratio(5*tp, 5*tp+4*fn+fp),
        "balanced_accuracy": float((recall+spec)/2),
        "alert_rate": ratio(tp+fp, pos+neg),
        "mortality_prevalence": ratio(pos, pos+neg),
        "mean_predicted_probability": float(np.average(p, weights=w)),
    }


def build_group_specs(groups, subject_ids, y):
    specs = []
    # Overall is a reference, not part of across-subgroup gaps.
    all_indices = np.arange(len(y))
    entries = [("overall", "All validation stays", all_indices)]
    for dim in DIMENSIONS:
        for group in sorted(groups[dim].unique()):
            entries.append((dim, str(group), np.flatnonzero(groups[dim].to_numpy() == group)))
        require(sum(len(ix) for d, g, ix in entries if d == dim) == len(y),
                f"Subgroup coverage mismatch: {dim}")
    for dim, group, idx in entries:
        n = len(idx)
        patients = len(np.unique(subject_ids[idx]))
        positives = int(y[idx].sum())
        negatives = n - positives
        eligible = (n >= MIN_STAYS and patients >= MIN_PATIENTS
                    and positives >= MIN_POSITIVES and negatives >= MIN_NEGATIVES)
        comparison_eligible = eligible and dim != "overall" and group != "Unknown"
        specs.append({
            "dimension": dim, "subgroup": group, "indices": idx,
            "stays": n, "unique_patients": patients,
            "mortality_cases": positives, "survival_cases": negatives,
            "eligible": bool(eligible), "comparison_eligible": bool(comparison_eligible),
        })
    return specs


def confidence_interval(values, reps):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) < reps * MIN_VALID_BOOTSTRAP_FRACTION:
        return np.nan, np.nan, int(len(finite))
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return float(lower), float(upper), int(len(finite))


def evaluate_subgroups(groups, subject_ids, y, p, reps=BOOTSTRAP_REPS):
    """
    Resample patients globally, retaining all of each patient's ICU stays.
    One draw is shared across subgroups, including across intersection groups.
    CIs quantify internal sample uncertainty; no threshold optimization.
    """
    require(reps > 0, "Bootstrap reps must be positive")
    specs = build_group_specs(groups, subject_ids, y)
    patients, codes = np.unique(subject_ids, return_inverse=True)
    n_patients = len(patients)
    rng = np.random.default_rng(SEED)
    arrays = {}
    points = {}
    for index, spec in enumerate(specs):
        idx = spec["indices"]
        if spec["eligible"]:
            points[index] = weighted_metrics(y[idx], p[idx])
            arrays[index] = np.full((reps, len(METRICS)), np.nan, dtype=float)
        else:
            points[index] = {name: np.nan for name in METRICS}

    print(f"\nPATIENT-CLUSTER BOOTSTRAP: {reps} repetitions | {len(arrays)} eligible groups")
    print("=" * 60)
    for rep in range(reps):
        sampled = rng.integers(0, n_patients, size=n_patients)
        counts = np.bincount(sampled, minlength=n_patients)
        weights = counts[codes]
        for index, destination in arrays.items():
            idx = specs[index]["indices"]
            computed = weighted_metrics(y[idx], p[idx], weights[idx])
            destination[rep] = [computed[key] for key in METRICS]
        if (rep+1) % 100 == 0 or rep+1 == reps:
            print(f"Bootstrap: {rep+1}/{reps}")

    summary_rows, ci_rows = [], []
    for index, spec in enumerate(specs):
        row = {key: value for key, value in spec.items() if key != "indices"}
        row["eligibility_status"] = "eligible" if spec["eligible"] else "insufficient_support"
        row.update(points[index])
        summary_rows.append(row)
        if spec["eligible"]:
            for col, metric in enumerate(METRICS):
                lower, upper, valid = confidence_interval(arrays[index][:, col], reps)
                ci_rows.append({
                    "dimension": spec["dimension"], "subgroup": spec["subgroup"],
                    "metric": metric, "point_estimate": points[index][metric],
                    "ci_lower": lower, "ci_upper": upper, "valid_bootstrap_reps": valid,
                })
    gap_rows = []
    for dim in DIMENSIONS:
        indices = [i for i, s in enumerate(specs)
                   if s["dimension"] == dim and s["comparison_eligible"]]
        for metric in GAP_METRICS:
            available = [i for i in indices if np.isfinite(points[i][metric])]
            if len(available) < 2:
                gap_rows.append({"dimension": dim, "metric": metric, "compared_groups": len(available),
                                 "status": "insufficient_groups", "max_minus_min": np.nan,
                                 "minimum_group": "", "maximum_group": "",
                                 "ci_lower": np.nan, "ci_upper": np.nan, "valid_bootstrap_reps": 0})
                continue
            low = min(available, key=lambda i: points[i][metric])
            high = max(available, key=lambda i: points[i][metric])
            stack = np.column_stack([arrays[i][:, METRICS.index(metric)] for i in available])
            valid_rows = np.isfinite(stack).all(axis=1)
            sampled_gaps = np.max(stack[valid_rows], axis=1) - np.min(stack[valid_rows], axis=1)
            lower, upper, valid = confidence_interval(sampled_gaps, reps)
            gap_rows.append({
                "dimension": dim, "metric": metric, "compared_groups": len(available),
                "status": "descriptive_gap",
                "max_minus_min": points[high][metric] - points[low][metric],
                "minimum_group": specs[low]["subgroup"], "maximum_group": specs[high]["subgroup"],
                "ci_lower": lower, "ci_upper": upper, "valid_bootstrap_reps": valid,
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(ci_rows), pd.DataFrame(gap_rows)


def plot_metric_forest(summary, ci, dimension, metric, output):
    data = summary[(summary["dimension"] == dimension) & summary["eligible"]].copy()
    data = data.merge(ci[(ci["dimension"] == dimension) & (ci["metric"] == metric)],
                      on=["dimension", "subgroup"], how="left")
    data = data[data[metric].notna()].sort_values(metric)
    fig, ax = plt.subplots(figsize=(10, max(3, len(data)*.5+1.8)))
    if data.empty:
        ax.text(.5,.5,"Insufficient eligible subgroups",transform=ax.transAxes,ha="center")
    else:
        positions = np.arange(len(data))
        for pos, (_, row) in zip(positions, data.iterrows()):
            if pd.notna(row["ci_lower"]) and pd.notna(row["ci_upper"]):
                ax.hlines(pos, row["ci_lower"], row["ci_upper"], color="#64748b", lw=2)
            ax.scatter(row[metric], pos, s=35, color="#2563eb", zorder=3)
        ax.set_yticks(positions, [f"{r.subgroup} (n={r.stays:,})"
                                   for r in data.itertuples()])
        overall = summary.loc[summary["dimension"] == "overall", metric].iloc[0]
        if pd.notna(overall):
            ax.axvline(overall, ls="--", color="gray", label="Overall")
            ax.legend(loc="best")
    if metric in ("roc_auc", "recall", "false_positive_rate"):
        ax.set_xlim(0,1)
    ax.set_xlabel(metric)
    ax.set_title(f"{dimension}: {metric} with patient-bootstrap 95% CI")
    ax.grid(axis="x",alpha=.2)
    fig.tight_layout()
    fig.savefig(output,dpi=180)
    plt.close(fig)


def create_plots(summary, ci, output):
    for dimension in ("recorded_sex", "age_band", "recorded_race_group",
                      "first_icu_unit", "sex_age_intersection"):
        plot_metric_forest(summary, ci, dimension, "roc_auc", output/f"{dimension}_roc_auc.png")

    # Both rates are relevant to equalized-odds-style diagnostics; show them
    # together without imposing a binary fair/unfair cutoff.
    data = summary[(summary["dimension"] == "recorded_race_group")
                   & summary["comparison_eligible"]].copy()
    fig, ax = plt.subplots(figsize=(10, max(4,len(data)*.55+2)))
    if data.empty:
        ax.text(.5,.5,"Insufficient eligible subgroups",transform=ax.transAxes,ha="center")
    else:
        loc = np.arange(len(data))
        ax.barh(loc-.18,data["recall"],height=.33,label="True-positive rate",color="#2563eb")
        ax.barh(loc+.18,data["false_positive_rate"],height=.33,label="False-positive rate",color="#d97706")
        ax.set_yticks(loc,data["subgroup"])
        ax.legend(loc="best")
    ax.set_xlim(0,1)
    ax.set_xlabel("Rate at locked threshold")
    ax.set_title("Recorded race groups: threshold-dependent rates")
    fig.tight_layout()
    fig.savefig(output/"race_threshold_rate_comparison.png",dpi=180)
    plt.close(fig)


def main():
    print("\nMIMIC-IV V3.1 SUBGROUP PERFORMANCE AND FAIRNESS AUDIT")
    print("=" * 60)
    config, model, model_path = load_locked_model()
    val, X, y = load_verified_validation()
    p = predict_probability(model, X)
    baseline_metrics = metrics(y, p)
    baseline_check = validate_baseline(y, p, baseline_metrics)

    print("\nDEMOGRAPHIC METADATA JOIN")
    print("=" * 60)
    raw_meta = fetch_demographics(val["stay_id"])
    meta = align_metadata(val, raw_meta)
    groups, mapping = make_subgroups(meta)
    print(f"Validation ICU stays matched: {len(meta):,}/{len(val):,}")
    print(f"Patient metadata matched: {int(meta['patient_matched'].sum()):,}")
    print(f"Admission metadata matched: {int(meta['admission_matched'].sum()):,}")
    print("Unknown values retained as separate audit groups.")
    # Fingerprint the local joined metadata without exporting patient rows.
    md_bytes = meta.sort_values("stay_id").to_csv(index=False, lineterminator="\n").encode("utf-8")
    metadata_fingerprint = hashlib.sha256(md_bytes).hexdigest()

    summary, ci, gaps = evaluate_subgroups(groups, val["subject_id"].to_numpy(), y, p)
    overall = summary[summary["dimension"]=="overall"].iloc[0]
    for key in ("roc_auc", "average_precision", "brier_score", "recall", "f2_score"):
        require(np.isclose(overall[key], baseline_metrics[key], atol=1e-10, rtol=0),
                f"Overall subgroup baseline mismatch: {key}")

    print("\nSUBGROUP PERFORMANCE SUMMARY")
    print("=" * 60)
    for dim in ["overall"] + DIMENSIONS:
        view = summary.loc[summary["dimension"]==dim,[
            "subgroup","stays","unique_patients","mortality_cases","eligibility_status",
            "roc_auc","average_precision","recall","false_positive_rate","f2_score",
            "brier_score","calibration_bias","mortality_prevalence",
        ]]
        print(f"\n{dim.upper()}")
        print(view.round(4).to_string(index=False,na_rep="N/A"))
    print("\nDESCRIPTIVE SUBGROUP GAPS (MAX - MIN)")
    print(gaps[gaps["metric"].isin(["roc_auc","recall","false_positive_rate","brier_score"])][
        ["dimension","metric","compared_groups","max_minus_min","ci_lower","ci_upper",
         "minimum_group","maximum_group"]].round(4).to_string(index=False,na_rep="N/A"))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    output = EXPERIMENT_DIR/"robustness"/"subgroup_fairness"/run_id
    output.mkdir(parents=True,exist_ok=False)
    summary.to_csv(output/"subgroup_performance.csv",index=False)
    ci.to_csv(output/"subgroup_confidence_intervals.csv",index=False)
    gaps.to_csv(output/"subgroup_disparity_gaps.csv",index=False)
    mapping.to_csv(output/"race_category_mapping.csv",index=False)
    create_plots(summary,ci,output)

    verify_file(model_path,MODEL_SHA256)
    verify_file(CONFIG_DIR/"final_model_config.json",CONFIG_SHA256)
    verify_file(CONFIG_DIR/"artifact_manifest.json",ARTIFACT_MANIFEST_SHA256)
    hashes = {f.name:sha256_file(f) for f in sorted(output.iterdir()) if f.is_file()}
    metadata = {
        "evaluation_status":"completed","phase":"9.5.4","run_id":run_id,
        "generated_at":datetime.now(timezone.utc).isoformat(),"experiment_id":EXPERIMENT_ID,
        "model_version":config["model_version"],"model_sha256":MODEL_SHA256,
        "configuration_sha256":CONFIG_SHA256,"artifact_manifest_sha256":ARTIFACT_MANIFEST_SHA256,
        "dataset_sha256":DATASET_SHA256,"split_manifest_sha256":SPLIT_SHA256,
        "source_code_sha256":sha256_file(Path(__file__)),
        "joined_demographic_metadata_sha256":metadata_fingerprint,
        "threshold":THRESHOLD,"threshold_rule":"probability >= threshold",
        "probability_method":"uncalibrated","evaluation_split":"validation",
        "validation_stays":len(val),"validation_patients":int(val["subject_id"].nunique()),
        "mortality_cases":int(y.sum()),
        "patient_metadata_matched":int(meta["patient_matched"].sum()),
        "admission_metadata_matched":int(meta["admission_matched"].sum()),
        "subgroup_dimensions":DIMENSIONS,
        "age_derivation":"anchor_age + year(ICU intime) - anchor_year; approximate shifted age",
        "age_bands":["Under 18","18–44","45–64","65–79","80+","Unknown"],
        "minimum_support":{"stays":MIN_STAYS,"patients":MIN_PATIENTS,
                           "mortality_cases":MIN_POSITIVES,"survival_cases":MIN_NEGATIVES},
        "bootstrap":{"repetitions":BOOTSTRAP_REPS,"seed":SEED,
                     "sampling_unit":"patient, sampled globally with replacement",
                     "interval":"2.5th and 97.5th percentiles",
                     "minimum_valid_fraction":MIN_VALID_BOOTSTRAP_FRACTION},
        "baseline_verification":baseline_check,
        "baseline_metrics":json_ready(baseline_metrics),
        "eligible_groups_including_overall":int(summary["eligible"].sum()),
        "total_groups_including_overall":len(summary),
        "limitations":[
            "Recorded sex and race are EHR descriptors, not inferred identity.",
            "Age is approximate and older anchor ages are top-coded by MIMIC-IV.",
            "Race mapping is deliberately broad; Other recorded is heterogeneous.",
            "Unknown groups are retained in summaries but excluded from disparity gaps.",
            "Minimum support rules are research reporting choices, not regulatory standards.",
            "Group-level AP depends on mortality prevalence; Brier and calibration bias also depend on risk distribution.",
            "Bootstrap intervals are descriptive and not simultaneous or multiplicity-adjusted; no fairness hypothesis is established.",
            "Subgroup gaps may reflect case mix, missingness, measurement practices, or sampling variation; not causal evidence of discrimination.",
            "Validation cohort only, not external or prospective clinical validation.",
            "No subgroup-specific thresholds or demographic features are introduced."
        ],
        "execution_constraints":{
            "model_retrained":False,"preprocessor_refitted":False,"threshold_changed":False,
            "probability_recalibrated":False,"test_set_predictions_performed":False,
            "existing_agentic_system_modified":False,"patient_level_outputs_saved":False,
        },
        "artifact_sha256":hashes,
    }
    path = output/"subgroup_fairness_metadata.json"
    path.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"subgroup_fairness_metadata.sha256").write_text(sha256_file(path)+"\n",encoding="ascii")
    print("\n"+"="*60)
    print("SUBGROUP PERFORMANCE AND FAIRNESS AUDIT COMPLETED")
    print(f"Eligible groups including overall: {int(summary['eligible'].sum())}/{len(summary)}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {sha256_file(path)}")
    print("Model, threshold and agents unchanged. No test-set predictions performed.")
    print("Descriptive research audit; not proof of clinical fairness.")


if __name__=="__main__":
    main()
