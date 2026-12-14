import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import random
import statistics
from time import perf_counter
import uuid

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.agents import graph_v3_1 as graph
from app.agents import reasoning_agent_v3_1 as reasoning
from app.agents import report_agent_v3_1 as reporter

MANIFEST_PATH = engine.PROJECT_DIR / "backend" / "outputs" / "validation" / "v3_candidate_split_manifest.csv"
MANIFEST_SHA256 = "ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a"
DATASET_SHA256 = "00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85"
EXPECTED_STAYS = {"training":47769,"validation":10186,"testing":10365}
EXPECTED_PATIENTS = {"training":38061,"validation":8157,"testing":8157}
SAMPLE_PER_SPLIT = 6
SEED = 42
PROB_TOL = 1e-10
SHAP_TOL = xai.ADD_TOL
DB_TRACE = ["supervisor_agent","data_agent","data_quality_agent","ml_agent",
            "explainability_agent","reasoning_agent","report_agent"]
MANUAL_TRACE = ["supervisor_agent","manual_input_agent",*DB_TRACE[2:]]
ALIAS = {"train":"training","training":"training","val":"validation",
         "validation":"validation","test":"testing","testing":"testing"}


class ValidationFailure(RuntimeError):
    """Controlled validation failed; never label a partial run as completed."""


def require(condition,message):
    if not condition:
        raise ValidationFailure(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest_bytes(path=MANIFEST_PATH,expected_hash=MANIFEST_SHA256):
    # Check exact bytes before reading membership. No silent hash replacement.
    return engine._verified_bytes(Path(path),expected_hash)


def parse_manifest(raw,expected_stays=EXPECTED_STAYS,expected_patients=EXPECTED_PATIENTS):
    """Only IDs and split labels are consumed, not outcomes or measurements."""
    try:
        reader=csv.DictReader(StringIO(raw.decode("utf-8-sig"),newline=""))
        fields=reader.fieldnames or []
        split_fields=[k for k in ("split","dataset_split") if k in fields]
        require(len(fields)==len(set(fields)) and {"stay_id","subject_id"}.issubset(fields)
                and len(split_fields)==1,"Unexpected split manifest header. Verify your saved manifest schema.")
        membership={}
        subjects=defaultdict(set)
        stays=Counter()
        for row in reader:
            require(None not in row,"Malformed CSV row.")
            stay,subject=int(row["stay_id"]),int(row["subject_id"])
            split=ALIAS.get(row[split_fields[0]].strip().lower())
            require(graph._valid_id(stay) and graph._valid_id(subject) and split is not None,
                    "Invalid split manifest identifier or partition.")
            require(stay not in membership,"Duplicate stay in split manifest.")
            membership[stay]=(subject,split)
            subjects[split].add(subject)
            stays[split]+=1
        require(dict(stays)==expected_stays,"Split stay counts differ from locked experiment.")
        require({k:len(v) for k,v in subjects.items()}==expected_patients,
                "Split patient counts differ from locked experiment.")
        require(not (subjects["training"] & subjects["validation"] or
                     subjects["training"] & subjects["testing"] or
                     subjects["validation"] & subjects["testing"]),
                "Patient leakage across saved partitions.")
        return membership
    except ValidationFailure:
        raise
    except (ValueError,TypeError,KeyError,UnicodeError,csv.Error) as exc:
        raise ValidationFailure("Could not parse the verified split manifest.") from exc


def select_sample(membership,n=SAMPLE_PER_SPLIT,seed=SEED):
    """Deterministically select distinct patients, never select by outcome/risk."""
    rng=random.Random(seed)
    selected={}
    for split in ("training","validation"):
        by_subject=defaultdict(list)
        for stay,(subject,part) in membership.items():
            if part==split:
                by_subject[subject].append(stay)
        require(len(by_subject)>=n,"Not enough eligible distinct patients.")
        for subject in rng.sample(sorted(by_subject),n):
            stay=rng.choice(sorted(by_subject[subject]))
            selected[stay]=(subject,split)
    require(len(selected)==2*n and len({v[0] for v in selected.values()})==len(selected),
            "Sample patient independence check failed.")
    require(all(v[1] in ("training","validation") for v in selected.values()),
            "Held-out selection blocked.")
    return selected


class EligibleDatabaseLoader:
    """Protect the real DB adapter with a verified, per-run non-test allowlist."""
    def __init__(self,selected,delegate):
        self.allowed=dict(selected)
        self.delegate=delegate
        self.attempts=0
        self.real_lookups=0
        self.blocked=0
        self.last_rows={}
        require(all(v[1] in ("training","validation") for v in self.allowed.values()),
                "Non-development partition in allowlist.")

    def __call__(self,stay_id):
        self.attempts+=1
        if not graph._valid_id(stay_id) or stay_id not in self.allowed:
            self.blocked+=1
            raise graph.DataLookupIntegrityError("Stay not on verified non-test allowlist.")
        # Delegate to the actual Phase 10.6 SQL adapter; no duplicate query here.
        self.real_lookups+=1
        row=self.delegate(stay_id)
        if (not isinstance(row,Mapping) or set(row)!=set(graph.DB_COLUMNS)
                or not graph._valid_id(row["stay_id"]) or row["stay_id"]!=stay_id
                or not graph._valid_id(row["subject_id"])
                or row["subject_id"]!=self.allowed[stay_id][0]):
            raise graph.DataLookupIntegrityError("Source row does not match verified stay/subject membership.")
        raw={k:row[k] for k in engine.FEATURE_COLUMNS}
        try:
            normalized,_=engine.validate_features(quality.normalize_database_features(raw))
        except engine.PredictionInputError as exc:
            raise graph.DataLookupIntegrityError("Invalid source measurements.") from exc
        # Store exact normalized values only in process memory for dual-mode parity.
        self.last_rows[stay_id]=normalized
        return dict(row)


def near(a,b,tol,name):
    require(type(a) in (int,float) and type(b) in (int,float)
            and math.isfinite(a) and math.isfinite(b)
            and math.isclose(a,b,abs_tol=tol,rel_tol=0),f"Numeric inconsistency: {name}.")


def verify_report(result,mode,normalized,stay=None,subject=None):
    require(isinstance(result,dict) and result.get("workflow_status")=="complete"
            and not result.get("error"),
            f"{mode} workflow did not produce a complete report (status={result.get('workflow_status')}, "
            f"code={result.get('error_code')}).")
    require(result["trace"]==(DB_TRACE if mode=="database" else MANUAL_TRACE),
            "Unexpected graph trace.")
    require(result["input_mode"]==mode,"Graph input mode mismatch.")
    # Strict serialization includes the complete graph output, not only a preview.
    require(json.loads(json.dumps(result,allow_nan=False))==result,"Graph result not strict JSON.")
    report=result["final_report"]
    require(report["status"]=="complete" and report["research_only"] is True
            and report["report_schema_version"]==reporter.REPORT_SCHEMA_VERSION,
            "Report schema or research marker mismatch.")
    require(report["patient_information"]=={"stay_id":stay,"subject_id":subject},
            "Report identifier linkage mismatch.")
    require(report["input_mode"]==mode and report["clinical_features"]==normalized
            and report["feature_values_status"]=="available","Report feature values mismatch.")
    model=report["model_information"]
    for key,value in {
        "model_version":"v3_1_random_forest","experiment_id":engine.EXPERIMENT_ID,
        "model_sha256":engine.MODEL_SHA256,"configuration_sha256":engine.CONFIG_SHA256,
        "artifact_manifest_sha256":engine.ARTIFACT_MANIFEST_SHA256,
        "threshold":engine.THRESHOLD,"threshold_rule":engine.THRESHOLD_RULE,
        "threshold_strategy":"maximum_f2","probability_method":"uncalibrated",
        "observation_window_hours":24,"prediction_target":"In-hospital mortality",
    }.items():
        require(model.get(key)==value,f"Incorrect report model field: {key}.")
    m=report["mortality_assessment"]
    p=m["mortality_probability"]
    require(type(p) in (float,int) and math.isfinite(p) and 0<=p<=1,
            "Invalid report probability.")
    require(m["threshold"]==engine.THRESHOLD and m["threshold_rule"]==engine.THRESHOLD_RULE
            and m["predicted_class"]==int(p>=engine.THRESHOLD),
            "Locked classification mismatch.")
    require(m["mortality_percentage"]==round(p*100,2),"Rounded display mismatch.")
    q=report["data_quality"]
    missing=[k for k in engine.FEATURE_COLUMNS if normalized[k] is None]
    require(q["reference_verified"] is True and q["reference_run_id"]==quality.REFERENCE_RUN_ID
            and q["reference_csv_sha256"]==reasoning.REFERENCE_CSV_SHA256
            and q["reference_metadata_sha256"]==quality.REFERENCE_METADATA_SHA256,
            "Report training reference mismatch.")
    require(q["missing_count"]==len(missing) and set(q["missing_features"])==set(missing)
            and q["feature_count"]==11 and q["observed_feature_count"]==11-len(missing),
            "Missingness/count mismatch.")
    near(q["completeness_fraction"],(11-len(missing))/11,PROB_TOL,"completeness")
    ex=report["explainability"]
    require(ex["status"]=="verified" and ex["additivity_passed"] is True
            and ex["prediction_consistency_passed"] is True
            and ex["positive_class"]==1 and ex["model_output"]=="positive_class_probability"
            and ex["original_feature_count"]==11 and ex["transformed_feature_count"]==22,
            "SHAP verification not complete.")
    grouped=ex["grouped_contributions"]
    details=ex["detailed_contributions"]
    require(len(grouped)==11 and {r["feature"] for r in grouped}==set(engine.FEATURE_COLUMNS),
            "Grouped SHAP coverage mismatch.")
    names={f"numeric__{k}" for k in engine.FEATURE_COLUMNS}|{f"numeric__missingindicator_{k}" for k in engine.FEATURE_COLUMNS}
    require(len(details)==22 and {r["transformed_feature"] for r in details}==names,
            "Detailed SHAP coverage mismatch.")
    near(ex["baseline_probability"]+math.fsum(r["shap_value"] for r in grouped),p,SHAP_TOL,"grouped reconstruction")
    near(ex["baseline_probability"]+math.fsum(r["shap_value"] for r in details),p,SHAP_TOL,"detailed reconstruction")
    near(ex["reconstructed_probability"],p,SHAP_TOL,"reported reconstruction")
    near(ex["mortality_probability"],p,SHAP_TOL,"SHAP probability")
    for r in grouped:
        require(r["value"]==normalized[r["feature"]] and r["is_missing"]==(r["feature"] in missing),
                "Grouped feature value/missingness mismatch.")
        near(r["shap_value"],r["numerical_contribution"]+r["missing_indicator_contribution"],
             SHAP_TOL,"group contribution sum")
    require(report["reasoning"]["status"]=="complete" and report["limitations"] and report["disclaimer"],
            "Missing reasoning or research limitations.")
    require(report["validation"]["prediction_recomputed_by_report_agent"] is False and
            report["validation"]["explainability_recomputed_by_report_agent"] is False,
            "Report repeated inference.")
    return report


def compare_reports(a,b):
    """Compare equivalent research evidence; identifiers/mode/time may differ."""
    ma,mb=a["mortality_assessment"],b["mortality_assessment"]
    require(a["clinical_features"]==b["clinical_features"],"Raw feature parity failed.")
    require(a["model_information"]==b["model_information"],"Model metadata parity failed.")
    near(ma["mortality_probability"],mb["mortality_probability"],PROB_TOL,"mortality probability")
    for k in ("predicted_class","threshold","risk_status","threshold_relation","near_threshold"):
        require(ma[k]==mb[k],f"Classification/sensitivity parity failed: {k}.")
    qa,qb=a["data_quality"],b["data_quality"]
    require({k:v for k,v in qa.items() if k!="input_mode"}==
            {k:v for k,v in qb.items() if k!="input_mode"},"Data-quality parity failed.")
    ea,eb=a["explainability"],b["explainability"]
    near(ea["baseline_probability"],eb["baseline_probability"],SHAP_TOL,"SHAP baseline")
    max_shap=0.0
    for section,key,numeric in (
        ("grouped_contributions","feature",("shap_value","numerical_contribution","missing_indicator_contribution")),
        ("detailed_contributions","transformed_feature",("shap_value","transformed_value")),
    ):
        left={r[key]:r for r in ea[section]}
        right={r[key]:r for r in eb[section]}
        require(left.keys()==right.keys(),"SHAP feature alignment mismatch.")
        for k,r in left.items():
            s=right[k]
            require(r["feature"]==s["feature"] and r["is_missing"]==s["is_missing"],
                    "SHAP feature/missingness parity failed.")
            for field in numeric:
                near(r[field],s[field],SHAP_TOL,field)
                if field!="transformed_value":
                    max_shap=max(max_shap,abs(r[field]-s[field]))
    return abs(ma["mortality_probability"]-mb["mortality_probability"]),max_shap


def preflight():
    require(graph._trace_disabled(),"External tracing enabled; disable it before running.")
    raw=read_manifest_bytes()
    membership=parse_manifest(raw)
    selected=select_sample(membership)
    predictor=engine.get_predictor()
    ref=quality.get_training_reference()
    require(predictor.provenance.model_sha256==engine.MODEL_SHA256 and
            ref.csv_sha256==reasoning.REFERENCE_CSV_SHA256,"Artifact provenance mismatch.")
    print("Locked configuration, model, feature schema and reference: PASSED")
    print("Pinned split manifest and patient separation: PASSED")
    print(f"Manifest stays: {len(membership):,} | unique patients: {len({x[0] for x in membership.values()}):,}")
    print(f"Selected: {SAMPLE_PER_SPLIT} training + {SAMPLE_PER_SPLIT} validation (distinct patients)")
    print("Held-out test stays eligible for lookup: 0")
    return membership,selected


def invoke_timed(workflow,request):
    start=perf_counter()
    output=workflow.invoke(request)
    return output,perf_counter()-start


def validate_pair(workflow,loader,stay,subject):
    before=loader.real_lookups
    database,db_seconds=invoke_timed(workflow,{"input_mode":"database","stay_id":stay})
    require(loader.real_lookups==before+1,"Expected exactly one PostgreSQL lookup.")
    require(stay in loader.last_rows,"Verified source row not available.")
    normalized=deepcopy(loader.last_rows[stay])
    db_report=verify_report(database,"database",normalized,stay,subject)
    manual,manual_seconds=invoke_timed(workflow,{"input_mode":"manual","manual_features":normalized})
    require(loader.real_lookups==before+1,"Manual branch accessed PostgreSQL.")
    manual_report=verify_report(manual,"manual",normalized)
    prob_error,shap_error=compare_reports(db_report,manual_report)
    return db_report,manual_report,{"probability_difference":prob_error,
        "max_shap_difference":shap_error,"database_seconds":db_seconds,
        "manual_seconds":manual_seconds,
        "has_missing_features":db_report["data_quality"]["missing_count"]>0,
        "has_quality_warnings":db_report["data_quality"]["warning_count"]>0}


def block_heldout(workflow,loader,membership):
    heldout=next(k for k,v in membership.items() if v[1]=="testing")
    before=loader.real_lookups
    blocked=loader.blocked
    result=workflow.invoke({"stay_id":heldout})
    require(result.get("workflow_status")=="failed" and
            result.get("error_code")=="database_integrity_error" and
            result.get("trace")==DB_TRACE[:2] and "final_report" not in result,
            "Held-out routing guard failed.")
    require(loader.real_lookups==before and loader.blocked==blocked+1,
            "Held-out stay reached PostgreSQL delegate.")
    print("Held-out lookup guard: PASSED (blocked before SQL or inference)")


def latency(values):
    ordered=sorted(values)
    i=(len(ordered)-1)*.95
    lo=int(i)
    p95=ordered[lo]+(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])*(i-lo)
    return {"count":len(values),"mean_seconds":statistics.mean(values),
            "median_seconds":statistics.median(values),"p95_seconds":p95,
            "min_seconds":min(values),"max_seconds":max(values)}


def aggregate(records):
    return {
        "pairs":len(records),
        "maximum_probability_difference":max(r["probability_difference"] for r in records),
        "maximum_shap_component_difference":max(r["max_shap_difference"] for r in records),
        "pairs_with_missing_features":sum(r["has_missing_features"] for r in records),
        "pairs_with_quality_warnings":sum(r["has_quality_warnings"] for r in records),
        "database_latency":latency([r["database_seconds"] for r in records]),
        "manual_latency":latency([r["manual_seconds"] for r in records]),
    }


def verify_artifacts_unchanged():
    read_manifest_bytes()
    engine._verified_bytes(engine.CONFIG_DIR/"final_model_config.json",engine.CONFIG_SHA256)
    engine._verified_bytes(engine.CONFIG_DIR/"artifact_manifest.json",engine.ARTIFACT_MANIFEST_SHA256)
    engine._verified_bytes(engine.EXPERIMENT_DIR/"random_forest.joblib",engine.MODEL_SHA256)
    ref=quality._load_reference()  # Bypass cache for final disk integrity check.
    require(ref.csv_sha256==reasoning.REFERENCE_CSV_SHA256,"Reference changed.")
    print("Locked artifacts reverified after validation: PASSED")


def save_metadata(metadata):
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out=engine.EXPERIMENT_DIR/"system_validation_v3_1"/f"{stamp}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True,exist_ok=False)
    metadata={**metadata,"run_id":out.name,"generated_at":datetime.now(timezone.utc).isoformat()}
    data=(json.dumps(metadata,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf-8")
    path=out/"end_to_end_validation_metadata.json"
    path.write_bytes(data)
    sha=digest(data)
    (out/"end_to_end_validation_metadata.sha256").write_text(sha+"\n",encoding="ascii")
    require(digest(path.read_bytes())==sha,"Saved metadata verification failed.")
    return path,sha


def run_real():
    print("\nMIMIC-IV V3.1 END-TO-END SYSTEM VALIDATION")
    print("="*60)
    membership,selected=preflight()
    code_modules=(engine,quality,xai,reasoning,reporter,graph)
    loader=EligibleDatabaseLoader(selected,graph.load_stay_features_v3_1)
    workflow=graph.build_mortality_graph_v3_1(loader)
    require(set(graph.AGENT_NAMES).issubset(workflow.get_graph().nodes),"Missing registered graph nodes.")
    print("Eight-agent graph compilation: PASSED")
    block_heldout(workflow,loader,membership)
    records=defaultdict(list)
    first_pair=None
    print("\nACTUAL POSTGRESQL + MANUAL-MODE PARITY")
    print("="*60)
    for index,(stay,(subject,split)) in enumerate(selected.items(),1):
        db,manual,record=validate_pair(workflow,loader,stay,subject)
        records[split].append(record)
        if first_pair is None:
            first_pair=(stay,subject,db,manual)
        print(f"Case {index:02d} | {split}: PASSED | DB/manual report parity verified")
    # Repeat one existing eligible pair; no new stays are selected.
    stay,subject,first_db,first_manual=first_pair
    repeat_db,repeat_manual,repeat_record=validate_pair(workflow,loader,stay,subject)
    repeat_db_errors=compare_reports(first_db,repeat_db)
    repeat_manual_errors=compare_reports(first_manual,repeat_manual)
    print("Repeated actual database/manual request consistency: PASSED")
    require(loader.real_lookups==len(selected)+1,"Unexpected real DB lookup count.")
    require(loader.blocked==1,"Unexpected blocked lookup count.")
    invalid=workflow.invoke({"manual_features":{k:None for k in engine.FEATURE_COLUMNS}})
    require(invalid.get("workflow_status")=="rejected" and invalid.get("error_code")=="invalid_features"
            and invalid.get("trace")==MANUAL_TRACE[:3] and "final_report" not in invalid,
            "Rejected request did not stop before ML.")
    require(loader.real_lookups==len(selected)+1,"Unexpected DB lookup during invalid manual request.")
    print("Invalid manual request terminates before prediction: PASSED")
    verify_artifacts_unchanged()
    combined=records["training"]+records["validation"]
    stats=aggregate(combined)
    print("\nAGGREGATE VALIDATION RESULTS")
    print("="*60)
    print(f"Complete DB/manual pairs: {stats['pairs']}/{len(selected)}")
    print(f"Real PostgreSQL lookups: {loader.real_lookups} (includes one repeated stay)")
    print(f"Maximum probability difference: {stats['maximum_probability_difference']:.3e}")
    print(f"Maximum SHAP component difference: {stats['maximum_shap_component_difference']:.3e}")
    print(f"Mean database workflow seconds: {stats['database_latency']['mean_seconds']:.4f}")
    print(f"Mean manual workflow seconds: {stats['manual_latency']['mean_seconds']:.4f}")
    metadata={
        "phase":"10.7","evaluation_status":"completed","research_only":True,
        "experiment_id":engine.EXPERIMENT_ID,"model_version":"v3_1_random_forest",
        "model_sha256":engine.MODEL_SHA256,"configuration_sha256":engine.CONFIG_SHA256,
        "artifact_manifest_sha256":engine.ARTIFACT_MANIFEST_SHA256,
        "split_manifest_sha256":MANIFEST_SHA256,
        "historical_locked_dataset_sha256":DATASET_SHA256,
        "full_database_snapshot_refingerprinted":False,
        "reference_run_id":quality.REFERENCE_RUN_ID,
        "reference_csv_sha256":reasoning.REFERENCE_CSV_SHA256,
        "reference_metadata_sha256":quality.REFERENCE_METADATA_SHA256,
        "threshold":engine.THRESHOLD,"threshold_rule":engine.THRESHOLD_RULE,
        "probability_tolerance":PROB_TOL,"shap_tolerance":SHAP_TOL,
        "report_schema_version":reporter.REPORT_SCHEMA_VERSION,
        "feature_source":graph.FEATURE_TABLE,
        "seed":SEED,"selection_method":"sample distinct patients per non-test partition, then one stay per patient; no target or risk selection",
        "registered_agents":len(graph.AGENT_NAMES),
        "sample_counts":{"training":SAMPLE_PER_SPLIT,"validation":SAMPLE_PER_SPLIT,"testing":0},
        "real_database_lookups":loader.real_lookups,
        "blocked_heldout_lookup_attempts":loader.blocked,
        "manifest_stay_counts":EXPECTED_STAYS,"manifest_patient_counts":EXPECTED_PATIENTS,
        "split_aggregates":{k:aggregate(v) for k,v in records.items()},
        "overall_aggregate":stats,
        "repeatability":{"database_max_probability_difference":repeat_db_errors[0],
                         "database_max_shap_difference":repeat_db_errors[1],
                         "manual_max_probability_difference":repeat_manual_errors[0],
                         "manual_max_shap_difference":repeat_manual_errors[1]},
        "source_code_sha256":{m.__name__:digest(Path(m.__file__).read_bytes()) for m in code_modules}
                             | {"validation_script":digest(Path(__file__).read_bytes())},
        "execution_constraints":{
            "model_retrained":False,"threshold_changed":False,"probability_recalibrated":False,
            "test_set_predictions_performed":False,"heldout_feature_rows_retrieved":False,
            "mortality_targets_selected":False,"patient_level_reports_saved":False,
            "patient_identifiers_saved":False,"database_writes_performed":False,
            "original_agentic_system_modified":False,
        },
        "limitations":[
            "Small non-test integration sample; not a statistical performance or clinical validation study.",
            "Manifest fingerprint, split membership and selected row linkage verified; full live database feature snapshot was not re-fingerprinted.",
            "Timing is environment-specific, including real database access and in-process model cache; not a deployment benchmark.",
        ],
    }
    # Save aggregate metadata only, never IDs, raw features, individual predictions or reports.
    path,sha=save_metadata(metadata)
    print(f"Aggregate metadata saved: {path}")
    print(f"Metadata SHA256: {sha}")
    print("\nALL V3.1 END-TO-END SYSTEM VALIDATIONS PASSED")
    print("No held-out feature rows/predictions, no patient-level reports saved. Research use only.")


def fixture_tests():
    """Offline validation of membership, allowlist, and report comparison."""
    from app.agents.test_reasoning_agent_v3_1 import fixture
    from app.ml.test_predict_v3_1 import SYNTHETIC_A
    rows=b"stay_id,subject_id,split\n11,101,training\n22,202,validation\n33,303,testing\n"
    counts={"training":1,"validation":1,"testing":1}
    m=parse_manifest(rows,counts,counts)
    sample=select_sample(m,1,SEED)
    require(set(sample)=={11,22},"Unexpected synthetic sample.")
    calls=[]
    payload={**SYNTHETIC_A,"lactate_mean":None}
    def db(stay):
        calls.append(stay)
        return {"stay_id":stay,"subject_id":m[stay][0],**payload}
    loader=EligibleDatabaseLoader(sample,db)
    for rejected in (33,999):
        try:loader(rejected)
        except graph.DataLookupIntegrityError:pass
        else:raise AssertionError("Ineligible stay accepted")
    require(not calls and loader.blocked==2,"Ineligible lookup reached delegate.")
    loader(11)
    require(loader.real_lookups==1 and loader.last_rows[11]["lactate_mean"] is None,"Eligible lookup failed.")
    try:
        parse_manifest(rows.replace(b"33,303",b"33,101"),counts,counts)
    except ValidationFailure:pass
    else:raise AssertionError("Patient overlap accepted")
    bad=EligibleDatabaseLoader(sample,lambda stay:{**db(stay),"subject_id":999})
    try:bad(11)
    except graph.DataLookupIntegrityError:pass
    else:raise AssertionError("Wrong subject linkage accepted")
    def output(mode):
        ev=fixture(payload,.0413107121,input_mode=mode)
        rs=reasoning.build_reasoning_summary_v3_1(ev)
        ids={"stay_id":11,"subject_id":101} if mode=="database" else {}
        r=reporter.build_report_v3_1(ev,rs,**ids)
        return {"workflow_status":"complete","input_mode":mode,
                "trace":DB_TRACE if mode=="database" else MANUAL_TRACE,"final_report":r}
    a=verify_report(output("database"),"database",loader.last_rows[11],11,101)
    b=verify_report(output("manual"),"manual",loader.last_rows[11])
    require(compare_reports(a,b)==(0.,0.),"Fixture parity failed.")
    corrupted=deepcopy(b)
    corrupted["mortality_assessment"]["mortality_probability"]+=.01
    try:compare_reports(a,corrupted)
    except ValidationFailure:pass
    else:raise AssertionError("Contradictory report accepted")
    print("Manifest partition checks, held-out allowlist, wrong-linkage rejection and report parity: PASSED")
    print("ALL OFFLINE END-TO-END VALIDATOR FIXTURE TESTS PASSED")
    print("Actual PostgreSQL, LangGraph and trained-model execution NOT performed.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--preflight-only",action="store_true")
    group.add_argument("--fixtures-only",action="store_true")
    args=parser.parse_args()
    if args.fixtures_only:
        fixture_tests()
    elif args.preflight_only:
        preflight()
        print("PREFLIGHT PASSED. No database retrieval or predictions performed.")
    else:
        run_real()


if __name__=="__main__":
    main()
