"""Phase 10.10: offline verification and aggregate evidence consolidation.

No imports from model, graph, training, database or LLM modules. Hashes
existing local artifacts without deserializing joblib or parsing patient
records. Does not change any previously saved experiment.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

BACKEND = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "v3_1_20261210_233606_6bc720ca"
E = f"models/experiments/v3_1/{EXPERIMENT_ID}"
MODEL = "6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb"
CONFIG = "a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2"
MANIFEST = "2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c"
DATASET = "00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85"
SPLIT = "ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a"
REF = "1725b20b8ad20485e34daeaaaff033efb34e264207835493272782236ff439c8"
REF_CSV = "0800060af14c83fd1bf759ea3b80b82ab7f4123cf3331c091ee7bae78848bd60"
PROTOCOL = "2cbf49061f75fc35c12e8de9ad82b7c1138c012a8fd655099b9f6baa10c3ab5f"
STUDY = "65e7a77ec8f889af3572208ba0645a84d02fd368f9b7430ff67220ba14bf1fcc"
FINAL = "dcce973afc5a09348740cff6462b1a19c64360560b97a4688598afb7b7b56830"
THRESHOLD = 0.10802850450870666
STAYS = {"training": 47769, "validation": 10186, "testing": 10365}
PATIENTS = {"training": 38061, "validation": 8157, "testing": 8157}
CFG = E + "/final_model_configuration"
R = E + "/robustness"
ROB = R + "/consolidated_report/20261212_235412_031dba40"
DB = E + "/system_validation_v3_1/20261214_140334_82f3a41f"
AG = E + "/agentic_comparative_evaluation/20261214_162607_2667bfb7"
NS = E + "/neuro_symbolic_heldout_study/ns-v3.1-holdout-1.0.0"
ML = E + "/final_heldout_mortality_evaluation_v3_1"
OUTPUT = E + "/final_research_evidence_v1"
ROB_RUNS = {
    "9.5.1": ("missing_features", "20261212_222428_db114e5b", "missing_feature_robustness_metadata"),
    "9.5.2": ("measurement_noise", "20261212_224809_312a48fc", "measurement_noise_robustness_metadata"),
    "9.5.3": ("extreme_invalid_inputs", "20261212_230134_3dd68155", "extreme_invalid_input_metadata"),
    "9.5.4": ("subgroup_fairness", "20261212_233029_b434ddab", "subgroup_fairness_metadata"),
    "9.5.5": ("realistic_missingness", "20261212_233948_021e6fff", "realistic_missingness_metadata"),
    "9.5.6": ("prediction_stability", "20261212_234704_1571c113", "prediction_stability_metadata"),
}
ARMS = ("neural_only", "verification_only", "verification_correction")
LOCKED = {"experiment_id": EXPERIMENT_ID, "model_sha256": MODEL,
          "configuration_sha256": CONFIG, "artifact_manifest_sha256": MANIFEST,
          "threshold": THRESHOLD}
HEX = re.compile(r"[0-9a-f]{64}\Z")


class AuditError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise AuditError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def near(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-10)


def check_fields(obj, expected, label):
    for k, v in expected.items():
        require(obj.get(k) == v, f"{label}: mismatch in {k}")


def clean_relative(name):
    require(isinstance(name, str) and bool(name) and "\\" not in name
            and ":" not in name, "Unsafe relative artifact path.")
    parts = name.split("/")
    require(not any(x in ("", ".", "..") for x in parts), "Unsafe relative artifact path.")
    return PurePosixPath(name)


class Auditor:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.index = {}

    def path(self, rel):
        safe = clean_relative(rel)
        p = self.root.joinpath(*safe.parts)
        require(p.resolve().is_relative_to(self.root), "Artifact resolved outside project.")
        require(not p.is_symlink() and p.is_file(), f"Missing or linked artifact: {rel}")
        return p

    def verify(self, rel, expected, role, raw=False):
        require(isinstance(expected, str) and HEX.fullmatch(expected),
                f"Invalid SHA256 declaration: {rel}")
        path = self.path(rel)
        content = path.read_bytes() if raw else None
        actual = hashlib.sha256(content).hexdigest() if raw else sha(path)
        require(actual == expected, f"SHA256 mismatch: {rel}")
        if rel in self.index:
            require(self.index[rel]["sha256"] == expected, f"Conflicting fingerprint: {rel}")
        else:
            self.index[rel] = {"relative_path": rel, "sha256": actual,
                               "bytes": path.stat().st_size, "evidence_role": role}
        return content

    def metadata(self, stem, expected, role):
        rel = stem + ".json"
        data = self.verify(rel, expected, role, raw=True)
        sidecar = self.path(stem + ".sha256")
        side = sidecar.read_text(encoding="utf-8-sig").strip().split()
        require(bool(side) and side[0].lower() == expected, f"Sidecar mismatch: {stem}")
        self.verify(stem + ".sha256", sha(sidecar), "matching fingerprint sidecar")
        value = json.loads(data.decode("utf-8-sig"))
        require(isinstance(value, dict), f"Expected metadata object: {stem}")
        return value

    def children(self, folder, mapping, role):
        require(isinstance(mapping, dict) and bool(mapping), f"Missing artifact inventory: {folder}")
        for name, h in mapping.items():
            require(len(clean_relative(name).parts) == 1, f"Expected artifact filename: {folder}")
            self.verify(folder + "/" + name, h, role)


def audit(root):
    a = Auditor(root)
    config = a.metadata(CFG + "/final_model_config", CONFIG, "locked model configuration")
    a.metadata(CFG + "/artifact_manifest", MANIFEST, "locked original artifact manifest")
    check_fields(config, {"configuration_status": "locked", "experiment_id": EXPERIMENT_ID}, "config")
    check_fields(config["prediction"], {"threshold": THRESHOLD, "threshold_locked": True}, "prediction config")
    check_fields(config["model"], {"sha256": MODEL, "probability_method": "uncalibrated",
                                  "positive_class": 1}, "model config")
    a.verify(E + "/random_forest.joblib", MODEL, "locked fitted model bytes only")
    a.verify("backend/outputs/validation/v3_candidate_split_manifest.csv", SPLIT,
             "split manifest bytes only; no rows parsed")
    print("10.10.1 Locked model, configuration and split fingerprint: PASSED", flush=True)

    rob = a.metadata(ROB + "/consolidated_robustness_metadata",
                     "cc36a57e23753c47bcdf3c3d5c9c0b92022d5c0304398cb017e17428f443c2c8",
                     "consolidated validation robustness metadata")
    check_fields(rob, {**LOCKED, "phase": "9.5.7", "evaluation_status": "completed",
                       "research_only": True, "dataset_sha256": DATASET, "split_manifest_sha256": SPLIT,
                       "evidence_rows": 368}, "robustness consolidation")
    a.children(ROB, rob["artifact_sha256"], "consolidated robustness artifact")
    sources = {r["phase"]: r for r in rob["source_runs"]}
    require(len(rob["source_runs"]) == len(sources) == 6 and set(sources) == set(ROB_RUNS),
            "Robustness source inventory mismatch.")
    runs = {}
    for phase, (folder, run_id, stem) in ROB_RUNS.items():
        info = sources[phase]
        require(info["run_id"] == run_id, f"Unexpected robustness source run: {phase}")
        loc = f"{R}/{folder}/{run_id}"
        md = a.metadata(loc + "/" + stem, info["metadata_sha256"], "validation robustness metadata")
        check_fields(md, {**LOCKED, "phase": phase, "run_id": run_id,
                          "evaluation_status": "completed", "dataset_sha256": DATASET,
                          "split_manifest_sha256": SPLIT}, phase)
        a.children(loc, md["artifact_sha256"], "validation robustness artifact")
        require(len(md["artifact_sha256"]) == info["verified_artifacts"], "Robustness artifact count mismatch.")
        runs[phase] = md
    require(sources["9.5.3"]["metadata_sha256"] == REF
            and runs["9.5.3"]["artifact_sha256"]["training_reference_ranges.csv"] == REF_CSV,
            "Reference fingerprint mismatch.")
    print("10.10.1 Six validation robustness runs and reference: PASSED", flush=True)

    db = a.metadata(DB + "/end_to_end_validation_metadata",
                    "0e089c6427d5ae59addd2f2f2a009acbbe2532c980a894aa81d77e7c73714d3e",
                    "database/manual integration metadata")
    check_fields(db, {**LOCKED, "phase": "10.7", "evaluation_status": "completed", "research_only": True,
                      "split_manifest_sha256": SPLIT, "historical_locked_dataset_sha256": DATASET,
                      "reference_csv_sha256": REF_CSV, "reference_metadata_sha256": REF,
                      "registered_agents": 8, "sample_counts": {"training": 6, "validation": 6, "testing": 0},
                      "real_database_lookups": 13, "manifest_stay_counts": STAYS,
                      "manifest_patient_counts": PATIENTS}, "end-to-end")
    require(db["overall_aggregate"]["pairs"] == 12, "End-to-end pair count mismatch.")
    ag = a.metadata(AG + "/comparative_evaluation_metadata",
                    "f4318516f6ecaa42c16eee1d184aab98d455616e7e6169c6bf14eb5de7e719e2",
                    "synthetic component comparison metadata")
    check_fields(ag, {**LOCKED, "phase": "10.8", "research_only": True, "evaluation_status": "completed",
                      "reference_csv_sha256": REF_CSV, "reference_metadata_sha256": REF}, "agent comparison")
    a.children(AG, ag["artifact_sha256"], "synthetic component comparison artifact")
    require(len(ag["comparison_summary"]) == 4, "Synthetic configuration count mismatch.")
    print("10.10.1 System integration and component comparison: PASSED", flush=True)

    prot = a.metadata(NS + "/frozen_protocol", PROTOCOL, "frozen neuro-symbolic protocol")
    check_fields(prot, {"protocol_version": "ns-v3.1-holdout-1.0.0", "dataset_sha256": DATASET,
                        "split_manifest_sha256": SPLIT, "sample_size": 100, "sample_split": "testing",
                        "expected_split_stays": STAYS, "expected_split_patients": PATIENTS,
                        "maximum_correction_calls": 2, "research_only": True}, "frozen protocol")
    check_fields(prot["model"], LOCKED, "frozen model identity")
    check_fields(prot["reference"], {"reference_metadata_sha256": REF, "reference_csv_sha256": REF_CSV},
                 "frozen reference identity")
    code = prot["source_sha256"]
    require(isinstance(code, dict) and bool(code), "Empty frozen code inventory.")
    for name, h in code.items():
        rel = clean_relative(name)
        require(rel.suffix == ".py" and rel.parts[0] in ("ml", "agents", "neuro_symbolic"),
                "Unexpected source inventory path.")
        a.verify("backend/app/" + name, h, "frozen implementation source")
    current = {p.relative_to(a.root/"backend/app").as_posix() for p in
               (a.root/"backend/app/neuro_symbolic").glob("*.py")}
    require(current == {p for p in code if p.startswith("neuro_symbolic/")},
            "Frozen neuro-symbolic source inventory changed.")
    ns = a.metadata(NS + "/aggregate_heldout_results", STUDY, "neuro-symbolic held-out aggregate")
    check_fields(ns, {"status": "completed", "research_only": True, "sample_size": 100,
                      "protocol_sha256": PROTOCOL}, "held-out study")
    check_study(ns)
    require(not (a.root/NS/"run_incomplete.json").exists(), "Study incomplete marker exists.")
    print("10.10.1 Frozen code and 100-case held-out study: PASSED", flush=True)

    ml = a.metadata(ML + "/final_heldout_evaluation_metadata", FINAL, "full mortality test aggregate")
    check_fields(ml, {"status": "completed", "research_only": True, "experiment_id": EXPERIMENT_ID,
                      "model_sha256": MODEL, "configuration_sha256": CONFIG,
                      "manifest_sha256": MANIFEST, "dataset_sha256": DATASET, "split_manifest_sha256": SPLIT,
                      "test_stays": 10365, "test_patients": 8157, "threshold": THRESHOLD,
                      "probability_method": "uncalibrated", "bootstrap_reps": 1000}, "mortality test")
    a.children(ML, ml["artifact_sha256"], "full test aggregate output")
    require(not (a.root/ML/"run_incomplete.json").exists(), "Final mortality incomplete marker exists.")
    marker = json.loads(a.path(ML + "/run_started.json").read_text(encoding="utf-8"))
    a.verify("backend/app/ml/final_heldout_evaluation_v3_1.py", marker["source_sha256"],
             "final test evaluator source at execution")
    check_test(ml)
    print("10.10.2 Full mortality results and numerical cross-checks: PASSED", flush=True)
    print("10.10.3 Neuro-symbolic paired outcomes and conditional metrics: PASSED", flush=True)
    return a, {"robustness": rob, "validation": runs["9.5.1"]["baseline_metrics"],
               "db": db, "agent": ag, "protocol": prot, "neuro": ns, "mortality": ml}


def check_test(ml):
    m = ml["metrics"]
    tn, fp, fn, tp = (m[k] for k in ("true_negatives", "false_positives", "false_negatives", "true_positives"))
    require(all(type(n) is int and n >= 0 for n in (tn, fp, fn, tp)), "Invalid confusion counts.")
    n = ml["test_stays"]
    require(tn+fp+fn+tp == n and fn+tp == ml["test_mortality_cases"]
            and tn+fp == ml["test_nonmortality_cases"] and min(fn+tp, tn+fp, tp+fp, tn+fn)>0,
            "Confusion matrix and cohort totals disagree.")
    expected = {"accuracy": (tn+tp)/n, "recall": tp/(tp+fn), "specificity": tn/(tn+fp),
                "precision": tp/(tp+fp), "negative_predictive_value": tn/(tn+fn),
                "observed_mortality_rate": (fn+tp)/n, "alert_rate": (tp+fp)/n,
                "f1_score": 2*tp/(2*tp+fp+fn), "f2_score": 5*tp/(5*tp+4*fn+fp),
                "balanced_accuracy": (tp/(tp+fn)+tn/(tn+fp))/2,
                "calibration_mean_error": m["mean_probability"]-(fn+tp)/n}
    require(all(near(m[k],v) for k,v in expected.items()), "Mortality metrics disagree with counts.")
    require(sum(x["stays"] for x in ml["calibration_bins"]) == n, "Calibration bin totals disagree.")
    ece = sum(x["stays"]*abs(x["mean_predicted_probability"]-x["observed_mortality_fraction"])
              for x in ml["calibration_bins"] if x["stays"])/n
    require(near(ece,m["expected_calibration_error_10_equal_width_bins"]), "Calibration ECE mismatch.")
    for key, ci in ml["confidence_intervals"].items():
        bounds = ci["ci95_percentile"]
        require(bounds is None or (len(bounds)==2 and all(math.isfinite(x) for x in bounds)
                and bounds[0] <= bounds[1]), f"Invalid test confidence interval: {key}")
        require(0 <= ci["valid_replicates"] <= ml["bootstrap_reps"], "Invalid test bootstrap count.")


def check_study(ns):
    n = ns["sample_size"]
    arms = ns["analysis"]["arms"]
    require(set(arms) == set(ARMS), "Unexpected comparative arms.")
    for name, x in arms.items():
        issued, good, bad, absent = (x[k] for k in ("issued", "compliant_deliveries",
                                                     "noncompliant_deliveries", "non_delivery_count"))
        require(x["cases"] == n and issued+absent == n and good+bad == issued
                and all(type(v) is int and v >= 0 for v in (issued,good,bad,absent)),
                f"Invalid outcome totals: {name}")
        for key, count in (("issued_rate", issued), ("compliant_delivery_rate", good),
                          ("noncompliant_delivery_rate",bad),("non_delivery_rate",absent)):
            require(near(x[key],count/n), f"Invalid delivery rate: {name}")
        for c in (x["candidate_metrics"], x["issued_claim_metrics"]):
            claims, violations = c["parsed_claims"], c["violating_claims"]
            require(type(claims) is int and type(violations) is int and 0 <= violations <= claims,
                    "Invalid claim counts.")
            if claims:
                require(near(c["claim_violation_rate"],violations/claims), "Claim rate mismatch.")
            else:
                require(c["claim_violation_rate"] is None and c["strict_evidence_traceability_rate"] is None,
                        "Undefined no-claim rates must be null.")
    require(arms[ARMS[0]]["candidate_metrics"] == arms[ARMS[1]]["candidate_metrics"],
            "Initial matched draft metrics differ.")
    require(arms[ARMS[1]]["noncompliant_deliveries"] == arms[ARMS[2]]["noncompliant_deliveries"] == 0,
            "Verification gate delivered a noncompliant report.")
    require(ns["corrected"] == 79 and ns["explicit_abstention_count"] == 21
            and ns["initial_verified"] == 0 and sum(ns["outcomes"].values()) == n,
            "Correction and abstention count mismatch.")
    c = primary_comparison(ns)
    a,b = arms[ARMS[1]],arms[ARMS[2]]
    for key, delta in (("compliant_delivery",b["compliant_delivery_rate"]-a["compliant_delivery_rate"]),
                       ("effective_supported_coverage",b["effective_supported_coverage_all_cases"]-a["effective_supported_coverage_all_cases"]),
                       ("seconds",b["mean_seconds"]-a["mean_seconds"]),
                       ("candidate_claim_violation_rate",b["candidate_metrics"]["claim_violation_rate"]-a["candidate_metrics"]["claim_violation_rate"]),
                       ("candidate_strict_traceability",b["candidate_metrics"]["strict_evidence_traceability_rate"]-a["candidate_metrics"]["strict_evidence_traceability_rate"])):
        require(near(c[key]["difference_b_minus_a"],delta), f"Paired difference mismatch: {key}")
    mc = c["compliant_delivery_mcnemar"]
    up,down = mc["improved"], mc["worsened"]
    require(up-down == b["compliant_deliveries"]-a["compliant_deliveries"] and 0 <= up+down <= n,
            "Discordant-pair totals inconsistent.")
    p = min(1.,2*sum(math.comb(up+down,k) for k in range(min(up,down)+1))/2**(up+down)) if up+down else 1.
    require(math.isclose(p,mc["exact_two_sided_p"],rel_tol=1e-10,abs_tol=0), "McNemar result mismatch.")


def primary_comparison(ns):
    analysis = ns["analysis"]
    key = "verification_only__vs__verification_correction"
    require(analysis["primary_comparison"] == key, "Unexpected primary comparison.")
    return analysis["paired_comparisons"][key]


def csv_write(path, rows):
    require(bool(rows), "Empty export table.")
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_text(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)


def tables(d):
    ml,ns = d["mortality"],d["neuro"]
    mortality = []
    for k,v in ml["metrics"].items():
        interval = ml["confidence_intervals"].get(k,{}).get("ci95_percentile")
        mortality.append({"metric": k, "validation": d["validation"].get(k),
                          "held_out_test": v, "test_ci95_lower": interval[0] if interval else None,
                          "test_ci95_upper": interval[1] if interval else None})
    neuro = []
    for arm in ARMS:
        a = ns["analysis"]["arms"][arm]
        row = {"configuration":arm, **{k:a[k] for k in (
               "cases","issued","compliant_deliveries","noncompliant_deliveries","non_delivery_count",
               "issued_rate","compliant_delivery_rate","effective_supported_coverage_all_cases","mean_seconds")}}
        lo,hi = a["compliant_delivery_rate_ci95_wilson"]
        row.update(compliant_delivery_ci95_lower=lo,compliant_delivery_ci95_upper=hi)
        for prefix,key in (("candidate","candidate_metrics"),("issued","issued_claim_metrics")):
            row.update({prefix+"_"+k:v for k,v in a[key].items()})
        neuro.append(row)
    paired=[]
    for k,x in primary_comparison(ns).items():
        if "difference_b_minus_a" in x:
            ci = x["ci95_paired_percentile"]
            paired.append({"endpoint":k,"difference":x["difference_b_minus_a"],
                           "ci95_lower":ci[0] if ci else None,"ci95_upper":ci[1] if ci else None,
                           "valid_bootstrap_draws":x.get("valid_bootstrap_draws")})
    return mortality,neuro,paired


def mappings():
    # Original labels from the supervisor-review draft, plus explicit proposed expansion.
    return [
        {"objective_or_question":"Define the cohort","evidence":"Frozen split and full test metadata","status":"Evidence verified; source cohort documentation still review","limitation":"Dataset version, inclusion/exclusion, missingness and timing audit must be documented separately."},
        {"objective_or_question":"Select a predictor","evidence":"Locked configuration; 9.5.1 validation baseline","status":"Locked final model verified; comparative training evidence not independently audited","limitation":"Report existing Logistic Regression/Random Forest selection and actual configurations; do not infer new training results."},
        {"objective_or_question":"Estimate performance / RQ1","evidence":"10.9.8 full test with 1,000 patient-cluster bootstrap replicates","status":"Verified aggregate evidence","limitation":"Retrospective, internal test performance only."},
        {"objective_or_question":"Assess sensitivity","evidence":"9.5.1–9.5.6 validation robustness plus consolidation","status":"Verified artifact chain","limitation":"Validation stress tests and subgroup differences do not establish deployment safety."},
        {"objective_or_question":"Verify reporting / RQ2","evidence":"10.7 DB/manual parity; 10.8 synthetic comparison; 10.9.7 held-out neuro-symbolic study","status":"Verified aggregate evidence","limitation":"Evidence consistency, not clinical diagnosis or causality."},
        {"objective_or_question":"Quantify cost / RQ3","evidence":"10.8 component timings; 10.9.7 matched LLM timing","status":"Verified aggregate evidence","limitation":"Different task scopes and timing regimes; do not pool milliseconds and seconds."},
        {"objective_or_question":"Proposed expanded RQ: Does bounded neuro-symbolic verification improve compliant evidence-linked delivery over neural-only and verification-only approaches?","evidence":"10.9.7 matched 100-patient experiment, primary McNemar test and paired bootstrap CIs","status":"Verified evidence; revised research question wording requires supervisor alignment","limitation":"Feedback and focused correction prompt are a combined intervention; no matched regeneration control."},
    ]


def checklist():
    return [
        ("Dataset version, cohort flow and complete missingness percentages","REVIEW REQUIRED","Verify extraction documentation; do not use reference quantile counts as whole-cohort missingness."),
        ("Leakage prevention and locked threshold","VERIFIED IN SAVED ARTIFACTS","Split fingerprint and prior completed validation records; no new feature reads."),
        ("Model selection and hyperparameters","PARTIAL","Final fitted hyperparameters verified; candidate training comparison and selection justification still document."),
        ("Final mortality performance and plots","VERIFIED","Full locked testing aggregate and named output artifacts verified."),
        ("Neuro-symbolic implementation and comparative study","VERIFIED","Frozen sources, protocol and held-out aggregate verified; local model digest recorded, not rechecked live."),
        ("Literature review, claims and Harvard citations","REVIEW REQUIRED","Confirm actual sources and update critical comparisons."),
        ("MIMIC-IV authorization, DUA, ethics approval and allowed storage","HUMAN CONFIRMATION REQUIRED","This script cannot verify authorization or certify compliance. Do not disclose patient-level data."),
        ("Dissertation chapters 4–6, abstract, figures and tables","REVIEW REQUIRED","Replace expected-results language with observed findings and limitations."),
        ("FastAPI/UI demonstration","SEPARATE TASK","Research evidence is not a production or clinical-deployment certificate."),
    ]


def md_report(d):
    m=d["mortality"]["metrics"]; ns=d["neuro"]; arms=ns["analysis"]["arms"]
    comp=primary_comparison(ns); c=comp["compliant_delivery"]
    a,b=arms[ARMS[1]],arms[ARMS[2]]; mc=comp["compliant_delivery_mcnemar"]
    lo,hi=c["ci95_paired_percentile"]
    lines=[
        "# V3.1 consolidated research evidence — Phase 10.10",
        "", "**Research use only. Retrospective experimental evidence, not clinical validation.**",
        "", "## 1. Cohort, locked predictor and evaluation scope",
        "", "The verified experiment uses 68,320 ICU stays from 54,375 distinct patients, with a patient-separated split of 47,769 training, 10,186 validation and 10,365 testing stays. The final Random Forest is fixed, uses 11 first-24-hour inputs and the uncalibrated probability threshold 0.10802850450870666. The 100-patient neuro-symbolic study uses one test stay per sampled patient; its outcome labels were not used to score generated reports. The subsequent mortality analysis uses every reserved stay; the two studies do not have independent patient cohorts.",
        "", "## 2. Final mortality model performance", "",
        f"On {d['mortality']['test_stays']:,} test stays ({d['mortality']['test_patients']:,} patients), "
        f"{d['mortality']['test_mortality_cases']:,} ended in hospital death ({100*m['observed_mortality_rate']:.2f}%). "
        f"AUROC was {m['roc_auc']:.4f}, average precision {m['average_precision']:.4f}, "
        f"recall {100*m['recall']:.2f}%, precision {100*m['precision']:.2f}% and F2 {m['f2_score']:.4f}. "
        f"The model identified {m['true_positives']:,} mortality cases and missed {m['false_negatives']:,}; "
        f"{m['false_positives']:,} nonmortality stays were classified positive. A majority-class classifier would have "
        f"{100*(1-m['observed_mortality_rate']):.2f}% accuracy but zero mortality recall. "
        f"Brier score was {m['brier_score']:.4f}, descriptive ten-bin ECE {m['expected_calibration_error_10_equal_width_bins']:.4f}.",
        "", "For confidence intervals and validation/test differences see mortality_performance.csv. The 1,000 patient-cluster resamples reflect uncertainty conditional on the frozen model; no test threshold selection or recalibration is justified.",
        "", "## 3. Validation robustness and integration",
        "", f"The six saved robustness phases and their consolidated {d['robustness']['evidence_rows']} evidence rows have been fingerprint-verified. See the original robustness report for stress and subgroup results. "
        f"The database/manual integration experiment verified {d['db']['overall_aggregate']['pairs']} matched non-test pairs, with maximum probability difference {d['db']['overall_aggregate']['maximum_probability_difference']:.3e}. "
        "The four-configuration component study used synthetic scenarios, not clinical labels; its functional coverage and warm timings are separate from the LLM experiment.",
        "", "## 4. Held-out neuro-symbolic comparison",
        "", "| Arm | Issued | Compliant | Noncompliant | Not delivered | Candidate violation | Candidate strict traceability | Mean s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        x=arms[name]; ca=x["candidate_metrics"]
        lines.append(f"| {name} | {x['issued']} | {x['compliant_deliveries']} | {x['noncompliant_deliveries']} | {x['non_delivery_count']} | {100*ca['claim_violation_rate']:.2f}% | {100*ca['strict_evidence_traceability_rate']:.2f}% | {x['mean_seconds']:.2f} |")
    lines += [
        "", f"Against verification alone, bounded correction improved compliant delivery by {100*c['difference_b_minus_a']:.1f} percentage points "
        f"(paired 95% CI {100*lo:.1f} to {100*hi:.1f}; exact McNemar p={mc['exact_two_sided_p']:.3e}, "
        f"{mc['improved']} improved and {mc['worsened']} worsened). "
        f"{ns['corrected']} cases were corrected and {ns['explicit_abstention_count']} abstained. "
        f"Mean extra time was {comp['seconds']['difference_b_minus_a']:.2f} s. "
        f"Effective supported coverage increased from {100*a['effective_supported_coverage_all_cases']:.2f}% to {100*b['effective_supported_coverage_all_cases']:.2f}%.",
        "", "Neural-only issuance is hypothetical. Candidate metrics are conditional on parseability, and omissions of required metadata dominate baseline constraint violations; these are not factual hallucination rates. Final issued output has zero violations by the gate's acceptance definition, and verification-only issued no claims (undefined issued claim rates, not zero). The combination of corrective feedback and focused evidence prompting is not an isolated causal estimate of feedback. Evidence traceability is agreement with frozen model-derived evidence, not clinical truth. The primary comparison is correction versus verification-only; secondary contrasts are exploratory.",
        "", "## 5. Research objectives and remaining requirements",
        "", "See objectives_and_questions.csv for the draft objective mapping and a proposed expanded research question. See supervisor_readiness.csv for outstanding documentation, ethical confirmation and writing. A verified artifact is not evidence of ethics approval, and no external validation or clinical benefit has been demonstrated.",
        "", "## 6. Reproducibility and provenance",
        "", "See evidence_index.csv for the verified files and hashes; implementation_environment.json records the frozen protocol's package versions and the final fitted hyperparameters. The fitted model and split file were hashed only; no deserialization, dataset access, database queries, prediction, LLM calls, new bootstrap draws or patient reports were performed during consolidation. The dataset fingerprint is cross-checked in the prior metadata, not recomputed here. Current Ollama installation was not queried. Frozen protocol and original result hashes remain unchanged.",
        "", "Full-test figures and originally manifest-covered aggregate figures are copied with hash verification. Neuro-symbolic figures are regenerated from the pinned aggregate JSON using the existing Phase 10.9.8 plotting helper; newly generated outputs are fingerprinted in the consolidation manifest. No patient-level artifacts are copied.",
    ]
    return "\n".join(lines)+"\n"


def build(root,a,d):
    out = Path(root)/OUTPUT
    require(not out.exists(), "Evidence directory already exists; preserve the previous package.")
    # FIGURES: only fixed names previously emitted as aggregate PNGs.
    copies = [(ML,x) for x in ("roc_curve.png","precision_recall_curve.png","confusion_matrix.png","calibration_plot.png")]
    copies += [(AG,x) for x in ("functional_coverage.png","workflow_latency.png","stage_ablation.png")]
    require(all(folder+"/"+name in a.index for folder,name in copies), "Missing verified figure.")
    # Use the already delivered phase 10.9.8 helper; it makes plots from aggregate numbers only.
    from . import report_neuro_symbolic_study_v3_1 as plots
    out.mkdir(parents=True,exist_ok=False)
    try:
        m,n,p = tables(d)
        csv_write(out/"mortality_performance.csv",m)
        csv_write(out/"neuro_symbolic_comparison.csv",n)
        csv_write(out/"paired_primary_comparison.csv",p)
        csv_write(out/"agentic_component_comparison.csv",d["agent"]["comparison_summary"])
        csv_write(out/"objectives_and_questions.csv",mappings())
        csv_write(out/"supervisor_readiness.csv",[
            {"requirement":x,"status":y,"action":z} for x,y,z in checklist()])
        csv_write(out/"evidence_index.csv",sorted(a.index.values(),key=lambda x:x["relative_path"]))
        write_text(out/"research_report.md",md_report(d))
        prot=d["protocol"]; ml=d["mortality"]
        env={"python_version_at_freeze":prot["python_version"],"packages_at_freeze":prot["packages"],
             "ollama_version_at_freeze":prot["ollama_version"],"local_model":prot["model_name"],
             "local_model_digest":prot["model_digest"],"draft_options":prot["draft_options"],
             "ruleset_version":prot["ruleset_version"],"maximum_correction_calls":prot["maximum_correction_calls"],
             "fitted_classifier_hyperparameters":ml["classifier_hyperparameters"]}
        write_text(out/"implementation_environment.json",json_bytes(env).decode("utf-8"))
        figs=out/"figures";figs.mkdir()
        for folder,name in copies:
            path=a.path(folder+"/"+name)
            dest=figs/name
            shutil.copyfile(path,dest)
            require(sha(dest)==a.index[folder+"/"+name]["sha256"],"Copied figure hash mismatch.")
        plots.plot_results(plots.table_rows(d["neuro"]),primary_comparison(d["neuro"]),figs)
        hashes={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
        manifest={"status":"completed","phase":"10.10","research_only":True,"experiment_id":EXPERIMENT_ID,
                  "created_at_utc":datetime.now(timezone.utc).isoformat(),"verified_source_files":len(a.index),
                  "frozen_protocol_sha256":PROTOCOL,"heldout_study_sha256":STUDY,
                  "final_mortality_sha256":FINAL,"artifact_sha256":hashes,
                  "consolidation_source_sha256":sha(Path(__file__)),
                  "figure_helper_source_sha256":sha(Path(plots.__file__)),
                  "no_new_predictions_or_patient_feature_access":True,
                  "human_review_required":True,
                  "verification_scope":"Pinned local artifact fingerprints and aggregate cross-checks; no independent clinical or ethical certification"}
        require(all(sha(a.path(rel))==entry["sha256"] for rel,entry in a.index.items()),
                "A verified source changed during consolidation.")
        require(all(sha(out/name)==h for name,h in hashes.items()),"New evidence artifact mismatch.")
        raw=json_bytes(manifest)
        with (out/"evidence_manifest.json").open("xb") as f: f.write(raw)
        write_text(out/"evidence_manifest.sha256",hashlib.sha256(raw).hexdigest()+"\n")
        require(all(sha(out/name)==h for name,h in hashes.items()),"New evidence artifact mismatch.")

    except BaseException:
        # Preserve partial build and fail closed; never overwrite previous experiment output.
        try: write_text(out/"BUILD_INCOMPLETE.txt","Consolidation incomplete. Preserve for diagnosis.\n")
        except OSError: pass
        raise
    print("10.10.4 Objective/RQ mapping exported")
    print("10.10.5 Reproducibility and human-review checklist exported")
    print("10.10.6 Evidence package completed:",out)
    print("Manifest SHA256:",hashlib.sha256(raw).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit-only",action="store_true")
    group.add_argument("--build-report",action="store_true")
    args=parser.parse_args()
    try:
        print("MIMIC-IV V3.1 PHASE 10.10 — FINAL RESEARCH EVIDENCE")
        a,d=audit(BACKEND.parent)
        print("Verified local source files:",len(a.index))
        if args.build_report:
            build(BACKEND.parent,a,d)
        else:
            print("Audit complete. No output written. Run --build-report next.")
        print("No database, patient feature access, model inference, or LLM calls. Research use only.")
    except AuditError as exc:
        print("AUDIT BLOCKED:",exc)
        raise SystemExit(1) from None
    except Exception as exc:
        # Source paths and known schema key names can be useful; avoid raw metadata values.
        key = exc.args[0] if isinstance(exc,KeyError) and exc.args and isinstance(exc.args[0],str) else None
        print("AUDIT BLOCKED:",type(exc).__name__, ("missing schema key: "+key) if key and key.isidentifier() else "")
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
