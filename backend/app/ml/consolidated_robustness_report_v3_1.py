import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

PROJECT_DIR = Path(__file__).resolve().parents[3]
EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"
EXPERIMENT_DIR = PROJECT_DIR / "models" / "experiments" / "v3_1" / EXPERIMENT_ID
LOCKED = {
    "experiment_id": EXPERIMENT_ID,
    "configuration_sha256": "a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2",
    "artifact_manifest_sha256": "2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c",
    "model_sha256": "6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb",
    "dataset_sha256": "00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85",
    "split_manifest_sha256": "ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a",
    "threshold": 0.10802850450870666,
    "probability_method": "uncalibrated",
    "threshold_rule": "probability >= threshold",
}
PHASES = {
    "9.5.1": ("missing_features", "missing_feature_robustness_metadata", "Missing-feature robustness"),
    "9.5.2": ("measurement_noise", "measurement_noise_robustness_metadata", "Measurement-noise robustness"),
    "9.5.3": ("extreme_invalid_inputs", "extreme_invalid_input_metadata", "Extreme and invalid inputs"),
    "9.5.4": ("subgroup_fairness", "subgroup_fairness_metadata", "Subgroup and fairness audit"),
    "9.5.5": ("realistic_missingness", "realistic_missingness_metadata", "Realistic missingness"),
    "9.5.6": ("prediction_stability", "prediction_stability_metadata", "Prediction stability"),
}
BASELINE = {"roc_auc": .7920263195952288, "average_precision": .37047524493186995,
            "brier_score": .08136013216718951, "log_loss": .28266722453068516}
SAFETY_KEYS = ("model_retrained", "preprocessor_refitted", "threshold_changed",
               "probability_recalibrated", "test_set_predictions_performed",
               "existing_agentic_system_modified", "patient_level_outputs_saved")
RUN_FORMAT = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked artifact: {path}")
    actual = sha(path)
    require(actual == expected, f"SHA256 mismatch: {path}")
    return actual


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_sidecar(path):
    require(path.is_file() and not path.is_symlink(), f"Missing fingerprint: {path}")
    parts = path.read_text(encoding="utf-8-sig").strip().split()
    require(parts, f"Empty fingerprint: {path}")
    value = parts[0].lower()
    require(re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"Invalid fingerprint: {path}")
    return value


def verify_locked_artifacts(experiment):
    config_dir = experiment / "final_model_configuration"
    for filename, key in (("final_model_config", "configuration_sha256"),
                          ("artifact_manifest", "artifact_manifest_sha256")):
        expected = LOCKED[key]
        require(read_sidecar(config_dir / (filename + ".sha256")) == expected,
                f"Locked sidecar mismatch: {filename}")
        verify(config_dir / (filename + ".json"), expected)
    verify(experiment / "random_forest.joblib", LOCKED["model_sha256"])
    config = read_json(config_dir / "final_model_config.json")
    require(config["configuration_status"] == "locked", "Configuration not locked")
    require(config["experiment_id"] == EXPERIMENT_ID, "Experiment mismatch")
    require(config["prediction"]["threshold_locked"] is True
            and config["prediction"]["threshold"] == LOCKED["threshold"], "Threshold mismatch")
    return config["model_version"]


def pick_run(experiment, phase, override=None):
    folder, stem, _ = PHASES[phase]
    root = experiment / "robustness" / folder
    require(root.is_dir(), f"Missing phase folder: {root}")
    if override is None:
        choices = sorted(p.name for p in root.iterdir()
                         if p.is_dir() and RUN_FORMAT.fullmatch(p.name))
        require(choices, f"No runs found: {root}")
        override = choices[-1]  # latest named run; fail on an incomplete run
    require(RUN_FORMAT.fullmatch(override) is not None, f"Invalid run ID: {override}")
    run = root / override
    require(run.is_dir() and not run.is_symlink(), f"Invalid run directory: {run}")
    path = run / (stem + ".json")
    digest = verify(path, read_sidecar(run / (stem + ".sha256")))
    md = read_json(path)
    require(md.get("phase") == phase and md.get("run_id") == override, f"Run identity mismatch: {phase}")
    require(md.get("evaluation_status") == "completed", f"Incomplete phase: {phase}")
    for key, value in LOCKED.items():
        require(md.get(key) == value, f"{phase}: locked {key} mismatch")
    require(md.get("evaluation_split", "validation" if phase == "9.5.3" else None) == "validation",
            f"{phase}: unexpected evaluation split")
    require(md["validation_stays"] == 10186, f"{phase}: validation size mismatch")
    require(md.get("mortality_cases", md.get("validation_mortality_cases")) == 1091,
            f"{phase}: mortality count mismatch")
    if "validation_patients" in md:
        require(md["validation_patients"] == 8157, f"{phase}: patient count mismatch")
    for key in SAFETY_KEYS:
        require(md["execution_constraints"].get(key) is False, f"{phase}: constraint failed: {key}")
    require(md["baseline_verification"]["probability_metrics_match_locked_validation"] is True,
            f"{phase}: baseline audit failed")
    for key, expected in BASELINE.items():
        require(math.isclose(md["baseline_metrics"][key], expected, rel_tol=0, abs_tol=1e-10),
                f"{phase}: baseline {key} mismatch")
    artifacts = md["artifact_sha256"]
    require(isinstance(artifacts, dict) and artifacts, f"{phase}: missing artifact manifest")
    for name, expected in artifacts.items():
        require(Path(name).name == name and name not in ("", ".", ".."),
                f"{phase}: unsafe artifact name")
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                f"{phase}: invalid artifact digest")
        verify(run / name, expected)
    return {"path": run, "metadata": md, "digest": digest, "artifacts": artifacts}


def rows(run, name):
    require(name in run["artifacts"], f"CSV not covered by manifest: {name}")
    with (run["path"] / name).open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    require(data, f"Empty evidence table: {name}")
    return data


def number(row, key):
    value = float(row[key])
    require(math.isfinite(value), f"Invalid numeric result: {key}")
    return value


def yes(value):
    return str(value).strip().lower() == "true"


def select(data, **match):
    found = [r for r in data if all(str(r[k]) == str(v) for k,v in match.items())]
    require(len(found) == 1, f"Expected one evidence row, got {len(found)}: {match}")
    return found[0]


def markdown_table(headers, data):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(v) for v in row) + " |" for row in data], ""]


def write_csv(path, data):
    require(data, f"No data for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def build_report(runs, model_version):
    b = runs["9.5.1"]["metadata"]["baseline_metrics"]
    evidence = []
    risks = []
    lines = [
        "# MIMIC-IV V3.1 — Consolidated robustness report",
        "",
        "**Scope: retrospective, internal validation; research use only.**",
        "",
        f"- Experiment: `{EXPERIMENT_ID}`",
        f"- Model: `{model_version}`",
        f"- Locked threshold: `{LOCKED['threshold']}` (classification uses probability >= threshold).",
        "- Validation cohort: 10,186 ICU stays, 8,157 patients, 1,091 mortality cases.",
        "- This report reads verified saved results only. It performs no inference, retraining or threshold selection.",
        "- Previous held-out test evaluation is separate; no test predictions are generated here.",
        "",
        "## 1. Run provenance and integrity", "",
        *markdown_table(["Phase", "Experiment", "Selected run", "Verified output files"],
                        [(p,PHASES[p][2],r["metadata"]["run_id"],len(r["artifacts"])) for p,r in runs.items()]),
        "All selected run metadata sidecars, declared artifacts and locked model/configuration fingerprints matched.",
        "Checksums establish consistency with recorded artifacts, not independent proof of correctness or clinical validity.",
        "",
        "## 2. Locked validation baseline", "",
        *markdown_table(["Metric","Value"],[(k,f"{b[k]:.6f}") for k in
            ("roc_auc","average_precision","f2_score","recall","precision","specificity","brier_score","log_loss")]),
    ]
    def add(phase, scenario, metric, value, unit, source, interpretation):
        evidence.append({"phase": phase, "scenario": scenario, "metric": metric, "value": value,
                         "unit": unit, "source_file": source, "interpretation": interpretation})
    def record_metrics(phase, data, file, suffix="", flip="flip_rate", coverage=None):
        for row in data:
            for k in ("roc_auc","average_precision","f2_score","recall","brier_score",flip):
                if k+suffix in row:
                    add(phase,row["scenario"],k,number(row,k+suffix),"fraction",file,"Validation scenario aggregate")
            if coverage:
                add(phase,row["scenario"],"coverage",number(row,coverage),"fraction",file,"Fraction of stays scored")
    # 9.5.1
    r = runs["9.5.1"]
    file = "missing_feature_summary.csv"
    missing = rows(r,file)
    require(len(missing) == r["metadata"]["scenario_count"], "Missing-feature scenario count mismatch")
    worst = min((x for x in missing if x["scenario"].startswith("missing_")),key=lambda x:number(x,"roc_auc"))
    require(worst["scenario"] == r["metadata"]["largest_single_feature_roc_auc_drop"], "Worst feature mismatch")
    all_missing = select(missing, scenario="all_features_missing")
    require(yes(all_missing["diagnostic_only"]), "All-missing diagnostic flag not set")
    record_metrics("9.5.1",missing,file)
    lines += ["## 3. Missing-feature robustness (9.5.1)","",
              *markdown_table(["Scenario","ROC-AUC","AP","F2","Recall","Flip rate"],
                [(x["scenario"],*[f"{number(x,k):.4f}" for k in ("roc_auc","average_precision","f2_score","recall","flip_rate")]) for x in missing]),
              f"Greatest single-feature ROC-AUC reduction: **{worst['scenario']}**.",
              "All-feature-missing inference was an offline diagnostic, not appropriate patient-specific prediction.",""]
    risks.append(("No measurements present", "Reject/withhold research prediction rather than use imputed-only probability.", "9.5.1, 9.5.3, 9.5.5"))
    # 9.5.2
    r = runs["9.5.2"]; file = "measurement_noise_summary.csv"; noise = rows(r,file)
    require(len(noise) == r["metadata"]["scenario_count"], "Noise scenario count mismatch")
    worst_noise = min(noise,key=lambda x:number(x,"roc_auc_mean"))
    require(worst_noise["scenario"] == r["metadata"]["lowest_mean_roc_auc_scenario"], "Worst noise scenario mismatch")
    record_metrics("9.5.2",noise,file,"_mean")
    lines += ["## 4. Measurement-noise robustness (9.5.2)","",
              *markdown_table(["Scenario","Draws","Mean ROC-AUC","Mean AP","Mean F2","Mean flip rate"],
                 [(x["scenario"],x["repetitions"],*[f"{number(x,k):.4f}" for k in ("roc_auc_mean","average_precision_mean","f2_score_mean","flip_rate_mean")]) for x in noise]),
              f"Lowest mean ROC-AUC: **{worst_noise['scenario']}**.",
              "Noise magnitudes are hypothetical aggregate-feature perturbations, not validated clinical instrument error models.",""]
    # 9.5.3
    r = runs["9.5.3"]; md = r["metadata"]
    invalid = rows(r,"invalid_input_test_results.csv")
    require(len(invalid) == md["invalid_cases"] == md["invalid_cases_rejected"], "Invalid case count mismatch")
    require(all(yes(x["test_passed"]) and x["status"]=="rejected" and not yes(x["prediction_performed"]) for x in invalid)
            and md["invalid_cases_model_calls"] == 0, "Invalid-case guard failed")
    natural = rows(r,"validation_guard_summary.csv")
    require(sum(int(x["stays"]) for x in natural)==10186, "Guard coverage mismatch")
    extreme = rows(r,"synthetic_extreme_input_results.csv")
    require(len(extreme)==md["valid_synthetic_cases"], "Synthetic case count mismatch")
    add("9.5.3","invalid synthetic requests","rejected_before_prediction",len(invalid),"cases","invalid_input_test_results.csv","Prototype offline guard")
    for x in natural:
        require(md["natural_validation_guard_counts"][x["status"]]==int(x["stays"]), "Guard count mismatch")
        add("9.5.3",x["status"],"stays",int(x["stays"]),"stays","validation_guard_summary.csv","Prototype data guard")
    lines += ["## 5. Extreme and invalid input testing (9.5.3)","",
              f"- Rejected invalid synthetic cases before prediction: **{len(invalid)}/{len(invalid)}**.",
              f"- Structurally valid synthetic cases: {len(extreme)}.",
              *markdown_table(["Natural input status","Stays","Rate"],[(x["status"],x["stays"],f"{number(x,'rate'):.2%}") for x in natural]),
              "Synthetic cases without observed outcomes cannot establish predictive accuracy. P01/P99 are empirical training quantiles, not clinical limits. Offline guards are not yet installed in the agent workflow.",""]
    risks.append(("Malformed or inconsistent inputs", "Integrate and test prototype structural validation before scoring in both input modes.", "9.5.3"))
    # 9.5.4
    r = runs["9.5.4"]; groups = rows(r,"subgroup_performance.csv"); gaps = rows(r,"subgroup_disparity_gaps.csv")
    cis = rows(r,"subgroup_confidence_intervals.csv")
    require(len(groups)==r["metadata"]["total_groups_including_overall"],"Subgroup count mismatch")
    require(sum(yes(x["eligible"]) for x in groups)==r["metadata"]["eligible_groups_including_overall"],"Eligible group count mismatch")
    for dim in {x["dimension"] for x in groups}:
        subset = [x for x in groups if x["dimension"] == dim]
        require(sum(int(x["stays"]) for x in subset)==10186, f"Group coverage mismatch: {dim}")
    def maybe(x,k):
        return f"{number(x,k):.4f}" if x.get(k,"").strip() else "Not estimated"
    lines += ["## 6. Subgroup and fairness audit (9.5.4)","",
              *markdown_table(["Dimension","Group","Stays","Deaths","Eligibility","ROC-AUC","Recall","F2"],
                 [(x["dimension"],x["subgroup"],x["stays"],x["mortality_cases"],x["eligibility_status"],
                   maybe(x,"roc_auc"),maybe(x,"recall"),maybe(x,"f2_score")) for x in groups]),
              "Descriptive subgroup gaps (including interval estimates where available):","",
              *markdown_table(["Dimension","Metric","Groups","Status","Max−min","Lower CI","Upper CI"],
                [(x["dimension"],x["metric"],x["compared_groups"],x["status"],maybe(x,"max_minus_min"),
                  maybe(x,"ci_lower"),maybe(x,"ci_upper")) for x in gaps]),
              f"Patient-cluster bootstrap interval rows: {len(cis)}. See the verified original interval CSV for group-specific intervals.",
              "Subgroup differences do not prove fairness or unfairness; case mix, coding, missing data and sample size may explain differences. No subgroup-specific thresholds were selected.",""]
    for x in gaps:
        if x["status"]=="descriptive_gap":
            add("9.5.4",x["dimension"],x["metric"]+"_max_minus_min",number(x,"max_minus_min"),"fraction","subgroup_disparity_gaps.csv","Descriptive eligible-group gap, not causal or adjusted")
    risks.append(("Subgroup performance variability", "Retain subgroup eligibility, confidence intervals and limitations; do not claim demographic fairness.", "9.5.4"))
    # 9.5.5
    r = runs["9.5.5"]; file = "simulated_missingness_summary.csv"; sim = rows(r,file)
    require(len(sim)==r["metadata"]["scenario_count"], "Realistic missingness scenario count mismatch")
    natural = rows(r,"natural_missingness_performance.csv")
    for dim in {x["dimension"] for x in natural}:
        require(sum(int(x["stays"]) for x in natural if x["dimension"]==dim)==10186,"Natural missingness coverage mismatch")
    require(r["metadata"]["all_missing_simulated_rows_withheld"] and r["metadata"]["matched_baseline_only_on_scored_rows"],"Missingness protocol mismatch")
    record_metrics("9.5.5",sim,file,"_mean",flip="flip_rate_scored",coverage="coverage_mean")
    lines += ["## 7. Realistic missingness (9.5.5)","",
              *markdown_table(["Scenario","Draws","Coverage","Mean ROC-AUC","Δ ROC-AUC vs matched baseline","Mean F2","Mean flip rate (scored)","Mean withheld"],
                [(x["scenario"],x["repetitions"],f"{number(x,'coverage_mean'):.4%}",
                  *[f"{number(x,k):.4f}" for k in ("roc_auc_mean","delta_roc_auc_mean","f2_score_mean","flip_rate_scored_mean","withheld_stays_mean")]) for x in sim]),
              "Metrics for simulated scenarios are conditional on scored stays; the matched baseline uses those same stays.",
              *markdown_table(["Natural missingness group","Stays","Deaths","ROC-AUC","Recall"],
                [(x["subgroup"],x["stays"],x["mortality_cases"],maybe(x,"roc_auc"),maybe(x,"recall")) for x in natural if x["dimension"]=="missing_domain"]),
              "Simulated training-derived masks are not a causal model of missingness. Natural groups have different case mix.",""]
    risks.append(("Partial missing measurements", "Preserve missingness indicators and report missing features; do not claim that imputation restores the lost measurements.", "9.5.1, 9.5.5"))
    # 9.5.6
    r = runs["9.5.6"]; md = r["metadata"]
    rep = rows(r,"computational_repeatability.csv")
    small = rows(r,"small_noise_summary.csv")
    margins = rows(r,"threshold_and_missingness_stability.csv")
    feature = rows(r,"single_measurement_summary.csv")
    require(len(rep)==md["computational_repeatability_checks"]==5,"Repeatability count mismatch")
    require(md["all_computational_checks_passed"] and all(yes(x["probability_repeatability_passed"]) and yes(x["non_boundary_classification_passed"]) and int(x["non_boundary_flips"])==0 for x in rep),"Computational repeatability failed")
    for x in rep:
        require(int(x["matches_within_tolerance"])==10186 and number(x,"max_absolute_difference")<=md["computational_tolerance"],"Repeatability tolerance mismatch")
    require(sum(int(x["repetitions"]) for x in small)==md["small_noise_runs"]==30,"Small-noise count mismatch")
    require(sum(int(x["repetitions"]) for x in feature)==md["single_measurement_runs"]==45,"Feature sensitivity count mismatch")
    record_metrics("9.5.6",small,"small_noise_summary.csv","_mean")
    record_metrics("9.5.6",feature,"single_measurement_summary.csv","_mean")
    for x in margins:
        if x["dimension"]=="threshold_margin":
            add("9.5.6",f"{x['noise_percent']}% noise; {x['subgroup']}","any_flip_rate",number(x,"any_flip_rate"),"fraction","threshold_and_missingness_stability.csv","At least one flip across draws")
    most_sensitive = max(feature,key=lambda x:number(x,"flip_rate_mean"))
    lines += ["## 8. Prediction stability (9.5.6)","",
              f"- Computational repeatability: {len(rep)}/{len(rep)} passed; maximum absolute probability difference {max(number(x,'max_absolute_difference') for x in rep):.3e}.",
              f"- Classification flips in exact-input checks: {sum(int(x['classification_flips']) for x in rep)} (non-boundary flips: 0).",
              *markdown_table(["Noise %","Draws","Mean ROC-AUC","Mean F2","Mean flip rate","Mean absolute p change (pp)"],
                [(x["noise_percent"],x["repetitions"],f"{number(x,'roc_auc_mean'):.4f}",f"{number(x,'f2_score_mean'):.4f}",f"{number(x,'flip_rate_mean'):.2%}",f"{100*number(x,'mean_absolute_probability_change_mean'):.3f}") for x in small]),
              *markdown_table(["Noise %","Margin","Stays","Any flip","Mean flip frequency"],
                [(x["noise_percent"],x["subgroup"],x["stays"],f"{number(x,'any_flip_rate'):.2%}",f"{number(x,'mean_flip_frequency'):.2%}") for x in margins if x["dimension"]=="threshold_margin"]),
              f"Largest mean flip rate under individual ±2% measurement perturbations: **{most_sensitive['feature_group']}**, {number(most_sensitive,'flip_rate_mean'):.2%}.",
              "Classification stability depends on threshold proximity and perturbation design. The range across draws is not a predictive confidence interval.",""]
    risks += [("Small input perturbations", "Report the full predicted probability and locked threshold; do not imply that the binary class is certain.", "9.5.2, 9.5.6"),
              ("Feature and measurement uncertainty", "Show data-quality information and sensitivity limitations without creating a clinical decision rule.", "9.5.1–9.5.6"),
              ("Generalizability", "Retain research-only labeling. External and prospective validation are still required for clinical claims.", "All phases")]
    lines += ["## 9. Proposed research integration checklist (not implemented)","",
              *markdown_table(["Issue","Proposed safeguard","Evidence"],risks),
              "These are proposed engineering measures, not validated care policies or new decision thresholds.","",
              "## 10. Source limitations",""]
    for p,r in runs.items():
        lines += [f"### {p} — {PHASES[p][2]}",""]
        lines += ["- "+s for s in r["metadata"].get("limitations",r["metadata"].get("notes",[]))]
        lines.append("")
    lines += ["## Conclusion","",
              "All six robustness result sets were successfully consolidated. This completion statement describes experiment execution and artifact integrity, not a guarantee that model robustness is acceptable.",
              "Proceed to research-system integration only with explicit input safeguards, uncertainty communication, and regression tests. The original locked threshold and model must remain unchanged.",""]
    return "\n".join(lines), evidence, [{"issue":a,"proposed_safeguard":b,"source_phase":c} for a,b,c in risks]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="append",default=[],metavar="PHASE=RUN_ID",
                        help="Pin a selected phase instead of using its latest named run.")
    args=parser.parse_args()
    overrides={}
    for item in args.run:
        phase,sep,run_id=item.partition("=")
        require(sep and phase in PHASES and phase not in overrides, f"Invalid selection: {item}")
        overrides[phase]=run_id
    print("\nMIMIC-IV V3.1 CONSOLIDATED ROBUSTNESS REPORT\n"+"="*60)
    version=verify_locked_artifacts(EXPERIMENT_DIR)
    print("Locked model and configuration: PASSED")
    runs={}
    for phase in PHASES:
        run=pick_run(EXPERIMENT_DIR,phase,overrides.get(phase))
        require(run["metadata"]["model_version"]==version,f"{phase}: model version mismatch")
        runs[phase]=run
        print(f"{phase}: {run['metadata']['run_id']} | {len(run['artifacts'])} artifacts verified")
    report,evidence,risks=build_report(runs,version)
    print("Aggregate evidence and cross-checks: PASSED")
    run_id=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    output=EXPERIMENT_DIR/"robustness"/"consolidated_report"/run_id
    output.mkdir(parents=True,exist_ok=False)
    (output/"robustness_report.md").write_text(report,encoding="utf-8")
    write_csv(output/"robustness_evidence.csv",evidence)
    write_csv(output/"proposed_integration_safeguards.csv",risks)
    manifest=[{"phase":p,"run_id":r["metadata"]["run_id"],"metadata_sha256":r["digest"],
               "verified_artifacts":len(r["artifacts"]),"relative_source_directory":str(r["path"].relative_to(EXPERIMENT_DIR))}
              for p,r in runs.items()]
    write_csv(output/"source_run_manifest.csv",manifest)
    hashes={f.name:sha(f) for f in sorted(output.iterdir())}
    md={**LOCKED,"phase":"9.5.7","run_id":run_id,"model_version":version,
        "evaluation_status":"completed","generated_at":datetime.now(timezone.utc).isoformat(),
        "research_only":True,"evaluation_split":"saved_validation_aggregates",
        "source_runs":manifest,"validation_stays":10186,"validation_patients":8157,
        "mortality_cases":1091,"evidence_rows":len(evidence),"safeguard_proposals":len(risks),
        "selection_policy":"Explicit --run override, otherwise latest named run; no silent fallback",
        "source_code_sha256":sha(Path(__file__)),
        "execution_constraints":{**{k:False for k in SAFETY_KEYS},"database_accessed":False,
                                 "model_loaded":False,"new_predictions_performed":False},
        "artifact_sha256":hashes}
    path=output/"consolidated_robustness_metadata.json"
    path.write_text(json.dumps(md,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"consolidated_robustness_metadata.sha256").write_text(sha(path)+"\n",encoding="ascii")
    print("\n"+"="*60+"\nCONSOLIDATED ROBUSTNESS REPORT COMPLETED")
    print(f"Verified phases: {len(runs)}/6 | Evidence rows: {len(evidence)}")
    print(f"Saved results: {output}")
    print(f"Metadata SHA256: {sha(path)}")
    print("No database access, new predictions, model or agent changes. Research use only.")


if __name__=="__main__":
    main()
