"""Phase 10.9.7: freeze first, then one local matched held-out experiment.

Do not run on actual MIMIC-derived data unless authorization/data handling
requirements have been confirmed for this local environment. No data sent
outside the pinned local Ollama process. No patient-level artifacts written.
"""
import argparse
from collections import Counter
import contextlib
import json
import math
import os

from . import config as c
from .study_protocol import (freeze,verify_frozen,manifest_and_sample,STUDY_DIR,
    SAMPLE_SIZE,DATASET_SHA256,MANIFEST_SHA256,EXPECTED_STAYS,EXPECTED_PATIENTS,
    StudyError,require,write_new,json_bytes,digest,file_hash,now)
from .study_metrics import matched_arms,summarize_study


def load_selected_features(membership,selected):
    """Reuse exactly the prior dataset/split integrity helpers. Local access only.

    These existing helpers can read the full locked local dataset for hash and
    partition checks. Outcomes are never used for sample selection or given to
    the graph, prompt, scoring or aggregate output. No clinical event replay.
    """
    import pandas as pd
    from app.ml.train_v3_1 import (load_data,load_split_metadata,verify_dataset_integrity,
        load_split_manifest,prepare_saved_splits,validate_splits)
    # Prior helpers normally print aggregates; suppress them to avoid accidental
    # local console disclosure from an unexpectedly changed loader.
    with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        df=load_data()
        metadata=load_split_metadata()
        dataset_hash=verify_dataset_integrity(df,metadata)
        manifest,manifest_hash=load_split_manifest(metadata)
        require(dataset_hash==DATASET_SHA256 and manifest_hash==MANIFEST_SHA256,
                "Locked dataset or split fingerprint mismatch.")
        train,val,test=prepare_saved_splits(df,manifest)
        validate_splits(df,train,val,test)
    for name,part in (("training",train),("validation",val),("testing",test)):
        require(len(part)==EXPECTED_STAYS[name] and part["subject_id"].nunique()==EXPECTED_PATIENTS[name]
                and part["stay_id"].is_unique,"Dataset partition mismatch.")
        # Confirm exact ID linkage against frozen manifest before selecting.
        for stay,subject in zip(part["stay_id"],part["subject_id"]):
            require(membership.get(int(stay))==(int(subject),name),"Dataset linkage mismatch.")
    # Explicitly project IDs and the 11 locked feature columns only.
    inputs=test[["stay_id","subject_id",*c.FEATURES]].set_index("stay_id",verify_integrity=True)
    rows=[]
    for stay,subject in selected:
        row=inputs.loc[stay]
        require(int(row["subject_id"])==subject,"Selected row linkage mismatch.")
        features={k:None if pd.isna(row[k]) else float(row[k]) for k in c.FEATURES}
        # No filtering of difficult/missing inputs. Graph rejection is counted.
        rows.append(features)
    require(len(rows)==SAMPLE_SIZE,"Selected feature count mismatch.")
    return rows


def run():
    from .neuro_symbolic_graph import neuro_symbolic_graph
    protocol,sha=verify_frozen()
    membership,selected=manifest_and_sample()
    neuro_symbolic_graph.get_graph()  # compile before timed case loop
    marker=STUDY_DIR/"run_started.json"
    # A single run under this protocol. A failed/aborted run remains documented;
    # do not silently delete this marker and restart after seeing results.
    write_new(marker,json_bytes({"status":"started","protocol_sha256":sha,"started_at_utc":now()}))
    records=[]
    reasons=Counter()
    outcomes=Counter()
    initial_audited=initial_verified=corrected=correction_calls=0
    try:
        rows=load_selected_features(membership,selected)
        print("Locked dataset hash, split, exact patient linkage: PASSED",flush=True)
        print("Starting",len(rows),"paired held-out cases. No patient values or outcomes printed.",flush=True)
        for index,features in enumerate(rows,1):
            result=neuro_symbolic_graph.invoke({"manual_features":features})
            # Only aggregate-relevant counts retained in memory; no raw drafts
            # or patient-level records written. Same initial for all arms.
            records.append(matched_arms(result))
            outcomes[result.status]+=1
            reasons[result.stop_reason]+=1
            correction_calls+=max(0,len(result.attempts)-1)
            initial_audited+=int(bool(result.attempts))
            initial_verified+=int(bool(result.attempts and result.attempts[0].audit.verified))
            corrected+=int(result.status=="corrected")
            del result
            if index%5==0 or index==len(rows):
                print(f"Processed {index}/{len(rows)} cases",flush=True)
        require(len(records)==SAMPLE_SIZE,"Study sample incomplete.")
        # Reverify frozen code, model, reference and local model identity.
        _,same_sha=verify_frozen()
        require(same_sha==sha,"Protocol changed during run.")
        analysis=summarize_study(records)
        denominator=initial_audited-initial_verified
        aggregate={
            "status":"completed","research_only":True,"protocol_sha256":sha,
            "completed_at_utc":now(),"sample_size":len(records),"outcomes":dict(outcomes),
            "stop_reasons":dict(reasons),"initial_drafts_audited":initial_audited,
            "initial_verified":initial_verified,"corrected":corrected,
            "recorded_correction_calls":correction_calls,
            "explicit_abstention_count":outcomes["abstained"],
            "explicit_abstention_rate":outcomes["abstained"]/len(records),
            "other_failure_or_rejection_count":outcomes["failed"]+outcomes["rejected_input"],
            "correction_rate_among_audited_initial_nonverified":corrected/denominator if denominator else None,
            "correction_rate_among_all_initial_nonverified":
                corrected/(len(records)-initial_verified) if len(records)>initial_verified else None,
            "analysis":analysis,
            "limitations":["Agreement with fixed model-derived structured evidence, not clinical truth",
                "Neural-only issuance is hypothetical for parseable drafts; no unverified report actually delivered",
                "Neural-only/verification-only latency estimated from shared graph stages; full system latency measured",
                "Paired bootstrap intervals approximate sampling uncertainty; zero-discordance intervals may degenerate",
                "Feedback and focused-prompt effect not isolated without an extra matched regeneration control",
                "Upstream failure and unassessable draft counts are retained; claim metrics are conditional on parseability",
                "No mortality outcome accuracy evaluation in this report"],
        }
        raw=json_bytes(aggregate)
        path=STUDY_DIR/"aggregate_heldout_results.json"
        write_new(path,raw)
        write_new(STUDY_DIR/"aggregate_heldout_results.sha256",(digest(raw)+"\n").encode("ascii"))
        require(file_hash(path)==digest(raw),"Aggregate output fingerprint mismatch.")
        print("\nAGGREGATE RESULTS")
        for name,a in analysis["arms"].items():
            print(name, json.dumps({k:a[k] for k in ("cases","issued_rate","compliant_delivery_rate",
                    "noncompliant_delivery_rate","effective_supported_coverage_all_cases","mean_seconds")}))
            print(" candidate claim metrics:",json.dumps(a["candidate_metrics"]))
            print(" issued claim metrics:",json.dumps(a["issued_claim_metrics"]))
        print("Paired primary comparison:",json.dumps(analysis["paired_comparisons"][analysis["primary_comparison"]]))
        print("Corrected:",corrected,"| Outcomes:",dict(outcomes))
        print("Results:",path)
        print("Metadata SHA256:",digest(raw))
        print("PHASE 10.9.7 HELD-OUT COMPARATIVE STUDY COMPLETED")
        print("No patient-level records, raw drafts, IDs or outcomes saved. Research use only.")
    except BaseException as exc:
        # No exception text or traceback (could contain sensitive source data).
        # Preserve marker, record counts, never silently resume or replace sample.
        try:
            write_new(STUDY_DIR/"run_incomplete.json",json_bytes({
                "status":"incomplete","protocol_sha256":sha,"stopped_at_utc":now(),
                "processed_cases":len(records),"failure_category":type(exc).__name__}))
        except OSError:
            pass
        print("Study incomplete. Do not discard the run or rerun to obtain better results.")
        print("Processed cases:",len(records),"| Failure category:",type(exc).__name__)
        raise SystemExit(1) from None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze",action="store_true",help="Freeze protocol without accessing feature rows.")
    mode.add_argument("--run",action="store_true",help="Run the fixed local held-out study ONCE.")
    parser.add_argument("--confirm-local-research-use",action="store_true",
        help="Confirm institutional/DUA permissions and local-only handling have been checked.")
    args=parser.parse_args()
    try:
        if args.freeze:
            freeze()
        else:
            require(args.confirm_local_research_use,
                "Confirm authorization and local handling before running on held-out data.")
            run()
    except Exception as exc:
        # This also covers preflight errors; never display raw input strings.
        print("Study command blocked:",type(exc).__name__)
        if isinstance(exc,StudyError):
            print(str(exc))
        print("No unverified/partial study should be reported as completed.")
        raise SystemExit(1) from None

if __name__=="__main__":
    main()
