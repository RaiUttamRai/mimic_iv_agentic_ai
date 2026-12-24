"""Final locked V3.1 mortality-model evaluation on the reserved test split.

Local research only. No LLM, no threshold tuning, fitting, calibration,
patient-level outputs, or case filtering. Metrics and plots are aggregate.
"""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,roc_auc_score,roc_curve,
                            precision_recall_curve,auc,log_loss)
from sklearn.exceptions import InconsistentVersionWarning

PROJECT_DIR=Path(__file__).resolve().parents[3]
EXPERIMENT_ID="v3_1_20261210_233606_6bc720ca"
EXPERIMENT_DIR=PROJECT_DIR/"models"/"experiments"/"v3_1"/EXPERIMENT_ID
OUTPUT=EXPERIMENT_DIR/"final_heldout_mortality_evaluation_v3_1"
MODEL_SHA="6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb"
CONFIG_SHA="a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2"
ARTIFACT_SHA="2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c"
DATA_SHA="00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85"
SPLIT_SHA="ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a"
THRESHOLD=0.10802850450870666
FEATURES=["heart_rate_mean","heart_rate_min","heart_rate_max","resp_rate_mean","spo2_mean",
          "map_mean","lactate_mean","creatinine_mean","hemoglobin_mean","platelets_mean","wbc_mean"]
STAYS={"training":47769,"validation":10186,"testing":10365}
PATIENTS={"training":38061,"validation":8157,"testing":8157}
BOOTSTRAP_REPS=1000
BOOTSTRAP_SEED=42032
CALIBRATION_BINS=10

class EvaluationError(RuntimeError):
    pass

def require(ok,message):
    if not ok:
        raise EvaluationError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

def json_bytes(value):
    return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf-8")

def write_new(path,data):
    with Path(path).open("xb") as f:
        f.write(data)

def safe_ratio(n,d):
    return float(n/d) if d else None


def verify_locked_files():
    from app.ml import predict_v3_1 as engine
    require(engine.MODEL_SHA256==MODEL_SHA and engine.CONFIG_SHA256==CONFIG_SHA
        and engine.ARTIFACT_MANIFEST_SHA256==ARTIFACT_SHA
        and engine.THRESHOLD==THRESHOLD and list(engine.FEATURE_COLUMNS)==FEATURES,
        "Predictor identity changed.")
    engine._verified_bytes(engine.CONFIG_DIR/"final_model_config.json",CONFIG_SHA)
    engine._verify_sidecar(engine.CONFIG_DIR/"final_model_config.sha256",CONFIG_SHA)
    engine._verified_bytes(engine.CONFIG_DIR/"artifact_manifest.json",ARTIFACT_SHA)
    engine._verify_sidecar(engine.CONFIG_DIR/"artifact_manifest.sha256",ARTIFACT_SHA)
    engine._verified_bytes(engine.EXPERIMENT_DIR/"random_forest.joblib",MODEL_SHA)
    from app.agents.validate_end_to_end_v3_1 import read_manifest_bytes,parse_manifest
    raw=read_manifest_bytes()
    require(digest(raw)==SPLIT_SHA,"Manifest mismatch.")
    return parse_manifest(raw,STAYS,PATIENTS)


def load_full_test(membership):
    from app.ml.train_v3_1 import (load_data,load_split_metadata,verify_dataset_integrity,
        load_split_manifest,prepare_saved_splits,validate_splits)
    # Existing loader can read the full locked local dataset solely for integrity.
    # Do not print row values or exceptions from data routines.
    with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        df=load_data()
        meta=load_split_metadata()
        data_hash=verify_dataset_integrity(df,meta)
        manifest,manifest_hash=load_split_manifest(meta)
        require(data_hash==DATA_SHA and manifest_hash==SPLIT_SHA,"Locked dataset mismatch.")
        train,val,test=prepare_saved_splits(df,manifest)
        validate_splits(df,train,val,test)
    require(len(df)==sum(STAYS.values()),"Dataset row count mismatch.")
    for name,part in (("training",train),("validation",val),("testing",test)):
        require(len(part)==STAYS[name] and part["subject_id"].nunique()==PATIENTS[name]
                and part["stay_id"].is_unique,"Invalid partition.")
        for stay,subject in zip(part["stay_id"],part["subject_id"]):
            require(membership.get(int(stay))==(int(subject),name),"Manifest row linkage mismatch.")
    # No exclusions, no target supplied to estimator, no fit_transform.
    X=test[FEATURES].apply(pd.to_numeric,errors="raise").astype(float).reset_index(drop=True)
    y=pd.to_numeric(test["mortality_target"],errors="raise").to_numpy()
    require(np.isin(y,[0,1]).all() and len(set(y))==2,"Invalid/missing test target.")
    require(not np.isinf(X.to_numpy()).any(),"Infinite test feature.")
    subjects=test["subject_id"].to_numpy()
    require(len(X)==STAYS["testing"] and len(subjects)==len(X),"Incomplete test split.")
    return X,y.astype(int),subjects


def checked_predictions(pipeline,X):
    require(list(pipeline.feature_names_in_)==FEATURES and list(pipeline.classes_)==[0,1],
            "Fitted feature/class order mismatch.")
    p=np.asarray(pipeline.predict_proba(X),dtype=float)
    require(p.shape==(len(X),2) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            and np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-10),"Invalid probability output.")
    return p[:,1]


def metrics(y,p,weights=None):
    y=np.asarray(y)
    p=np.asarray(p,dtype=float)
    require(y.ndim==p.ndim==1 and len(y)==len(p) and len(y)>0
            and np.isin(y,[0,1]).all() and np.isfinite(p).all()
            and ((p>=0)&(p<=1)).all(),"Invalid metric inputs.")
    w=np.ones(len(y),dtype=float) if weights is None else np.asarray(weights,dtype=float)
    require(w.shape==y.shape and np.isfinite(w).all() and (w>=0).all()
            and w.sum()>0,"Invalid weights.")
    klass=p>=THRESHOLD  # exact locked full precision; never round before comparison.
    tp=w[(y==1)&klass].sum(); fp=w[(y==0)&klass].sum()
    tn=w[(y==0)&~klass].sum(); fn=w[(y==1)&~klass].sum()
    n=tn+fp+fn+tp
    recall=safe_ratio(tp,tp+fn); specificity=safe_ratio(tn,tn+fp)
    precision=safe_ratio(tp,tp+fp)
    both=tp+fn>0 and tn+fp>0
    result={
        "roc_auc":float(roc_auc_score(y,p,sample_weight=w)) if both else None,
        "average_precision":float(average_precision_score(y,p,sample_weight=w)) if both else None,
        "accuracy":safe_ratio(tp+tn,n),"recall":recall,"specificity":specificity,
        "precision":precision,"negative_predictive_value":safe_ratio(tn,tn+fn),
        "f1_score":safe_ratio(2*tp,2*tp+fp+fn),
        "f2_score":safe_ratio(5*tp,5*tp+4*fn+fp),
        "balanced_accuracy":(recall+specificity)/2 if both else None,
        "brier_score":float(np.average((p-y)**2,weights=w)),
        "log_loss":float(log_loss(y,p,labels=[0,1],sample_weight=w)),
        "mean_probability":float(np.average(p,weights=w)),
        "observed_mortality_rate":safe_ratio(tp+fn,n),
        "alert_rate":safe_ratio(tp+fp,n),
        "calibration_mean_error":float(np.average(p-y,weights=w)),
        "true_negatives":int(tn),"false_positives":int(fp),
        "false_negatives":int(fn),"true_positives":int(tp),
    }
    return result

def calibration(y,p):
    index=np.minimum((p*CALIBRATION_BINS).astype(int),CALIBRATION_BINS-1)
    rows=[]
    for i in range(CALIBRATION_BINS):
        mask=index==i
        n=int(mask.sum())
        rows.append({"bin_lower":i/CALIBRATION_BINS,"bin_upper":(i+1)/CALIBRATION_BINS,
                     "stays":n,"mean_predicted_probability":float(p[mask].mean()) if n else None,
                     "observed_mortality_fraction":float(y[mask].mean()) if n else None})
    ece=sum(r["stays"]*abs(r["mean_predicted_probability"]-r["observed_mortality_fraction"])
            for r in rows if r["stays"])/len(y)
    return rows,float(ece)


CI_KEYS=("roc_auc","average_precision","accuracy","recall","specificity","precision",
         "negative_predictive_value","f1_score","f2_score","balanced_accuracy","brier_score",
         "log_loss","mean_probability","observed_mortality_rate","alert_rate","calibration_mean_error")

def cluster_bootstrap(y,p,subjects,reps=BOOTSTRAP_REPS):
    """Resample patients, retaining every ICU stay of each sampled patient."""
    _,codes=np.unique(subjects,return_inverse=True)
    n=int(codes.max())+1
    require(len(codes)==len(y) and n>1 and reps>0,"Invalid bootstrap setup.")
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draws={k:[] for k in CI_KEYS}
    for _ in range(reps):
        freq=np.bincount(rng.integers(0,n,size=n),minlength=n)
        result=metrics(y,p,freq[codes])
        for k in CI_KEYS:
            if result[k] is not None and math.isfinite(result[k]):
                draws[k].append(result[k])
    return {k:{"ci95_percentile":np.percentile(v,[2.5,97.5]).tolist() if v else None,
               "valid_replicates":len(v)} for k,v in draws.items()}


def csv_new(path,rows):
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(out,y,p,point,bins):
    # No threshold array or patient-level probabilities exported.
    fig,ax=plt.subplots(figsize=(6.4,5.2))
    fpr,tpr,_=roc_curve(y,p)
    ax.plot(fpr,tpr,color="#2563eb",label=f"ROC-AUC = {point['roc_auc']:.3f}",lw=2)
    ax.plot([0,1],[0,1],"--",color="#94a3b8",label="Chance")
    ax.scatter([1-point["specificity"]],[point["recall"]],color="#dc2626",zorder=4,label="Locked threshold")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Reserved test-set ROC curve",xlim=(0,1),ylim=(0,1.02))
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(out/"roc_curve.png",dpi=210); plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.4,5.2))
    precision,recall,_=precision_recall_curve(y,p)
    ax.step(recall,precision,where="post",color="#0d9488",label=f"Average precision = {point['average_precision']:.3f}",lw=2)
    ax.axhline(point["observed_mortality_rate"],ls="--",color="#94a3b8",label="Test prevalence")
    if point["precision"] is not None:
        ax.scatter([point["recall"]],[point["precision"]],color="#dc2626",zorder=4,label="Locked threshold")
    ax.set(xlabel="Recall",ylabel="Precision",title="Reserved test-set precision–recall curve",xlim=(0,1),ylim=(0,1.02))
    ax.legend(); fig.tight_layout(); fig.savefig(out/"precision_recall_curve.png",dpi=210); plt.close(fig)

    fig,ax=plt.subplots(figsize=(6,5))
    matrix=np.array([[point["true_negatives"],point["false_positives"]],
                     [point["false_negatives"],point["true_positives"]]])
    ax.imshow(matrix,cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{matrix[i,j]:,}",ha="center",va="center",fontsize=15,
                    color="white" if matrix[i,j] > matrix.max()/2 else "#0f172a")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Class 0","Class 1"],yticklabels=["Survived","Died"],
           xlabel="Predicted class",ylabel="Observed in-hospital outcome",title="Confusion matrix at locked threshold")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=210); plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.4,5.2))
    valid=[r for r in bins if r["stays"]]
    ax.plot([0,1],[0,1],"--",color="#94a3b8",label="Perfect calibration")
    ax.plot([r["mean_predicted_probability"] for r in valid],
            [r["observed_mortality_fraction"] for r in valid],"o-",color="#7c3aed",
            label="Test reliability (10 equal-width bins)")
    ax.set(xlabel="Mean predicted mortality probability",ylabel="Observed mortality fraction",
           title="Reserved test-set calibration (uncalibrated model)",xlim=(0,1),ylim=(0,1.02))
    ax.legend(loc="upper left"); fig.tight_layout(); fig.savefig(out/"calibration_plot.png",dpi=210); plt.close(fig)


def preflight():
    membership = verify_locked_files()

    from app.ml.predict_v3_1 import LockedMortalityPredictor

    config, pipeline, transformed = LockedMortalityPredictor._load()

    require(
        len(transformed) == 22
        and config["model"]["probability_method"] == "uncalibrated",
        "Locked pipeline mismatch."
    )

    print("Model, configuration, manifest and fitted pipeline: PASSED")
    print("Locked threshold:", THRESHOLD)

    print(
        "Reserved stays:", STAYS["testing"],
        "| Patients:", PATIENTS["testing"]
    )

    print("Preflight did not access feature rows or perform predictions.")

    return membership, config, pipeline


def jsonable_params(pipeline):
    # RandomForestClassifier.get_params(deep=False) is scalar/list/dict metadata.
    params=pipeline.named_steps["classifier"].get_params(deep=False)
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        raise TypeError("Unexpected hyperparameter type.")
    return json.loads(json.dumps(params,default=convert,allow_nan=False))


def run():
    membership,_,pipeline=preflight()
    require(not OUTPUT.exists(),"Final evaluation already started or completed; do not overwrite it.")
    OUTPUT.mkdir(parents=True,exist_ok=False)
    write_new(OUTPUT/"run_started.json",json_bytes({
        "status":"started","started_at_utc":utc(),"experiment_id":EXPERIMENT_ID,
        "model_sha256":MODEL_SHA,"dataset_sha256":DATA_SHA,"split_sha256":SPLIT_SHA,
        "threshold":THRESHOLD,"bootstrap_reps":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,
        "source_sha256":file_digest(Path(__file__))}))
    try:
        X,y,subjects=load_full_test(membership)
        print("Locked dataset fingerprint, patient separation and full test linkage: PASSED")
        p=checked_predictions(pipeline,X)
        point=metrics(y,p)
        bins,ece=calibration(y,p)
        point["expected_calibration_error_10_equal_width_bins"]=ece
        precision,recall,_=precision_recall_curve(y,p)
        point["pr_auc_trapezoidal"]=float(auc(recall,precision))
        print("Full locked test prediction completed:",len(y),"stays")
        print("Patient-cluster bootstrap:",BOOTSTRAP_REPS,"replications",flush=True)
        ci=cluster_bootstrap(y,p,subjects)
        make_figures(OUTPUT,y,p,point,bins)
        csv_new(OUTPUT/"performance_metrics.csv",[
            {"metric":k,"value":v,"ci95_lower":ci[k]["ci95_percentile"][0] if k in ci and ci[k]["ci95_percentile"] else None,
             "ci95_upper":ci[k]["ci95_percentile"][1] if k in ci and ci[k]["ci95_percentile"] else None}
            for k,v in point.items()])
        csv_new(OUTPUT/"calibration_bins.csv",bins)
        verify_locked_files()
        files={p.name:file_digest(p) for p in sorted(OUTPUT.iterdir()) if p.is_file()}
        report={"status":"completed","research_only":True,"completed_at_utc":utc(),
            "experiment_id":EXPERIMENT_ID,"model_version":"v3_1_random_forest",
            "model_sha256":MODEL_SHA,"configuration_sha256":CONFIG_SHA,"manifest_sha256":ARTIFACT_SHA,
            "dataset_sha256":DATA_SHA,"split_manifest_sha256":SPLIT_SHA,
            "test_stays":len(y),"test_patients":len(set(subjects)),
            "test_mortality_cases":int(y.sum()),"test_nonmortality_cases":int((y==0).sum()),
            "threshold":THRESHOLD,"threshold_rule":"probability >= threshold",
            "probability_method":"uncalibrated","classifier_hyperparameters":jsonable_params(pipeline),
            "input_features":FEATURES,"transformed_features":22,"metrics":point,
            "confidence_intervals":ci,"calibration_bins":bins,
            "bootstrap_reps":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,
            "bootstrap_unit":"patient cluster; all stays of sampled patients retained",
            "limitations":["No fitting, recalibration, threshold selection or test case exclusions",
                "Cluster bootstrap estimates uncertainty conditional on the frozen fitted model",
                "Test predictions on a subset were previously used as evidence in the locked neuro-symbolic study; mortality labels were not used in that study",
                "Calibration describes the existing uncalibrated probabilities, not clinical validation",
                "Full retrospective test performance does not establish deployment safety"],
            "artifact_sha256":files}
        raw=json_bytes(report)
        write_new(OUTPUT/"final_heldout_evaluation_metadata.json",raw)
        write_new(OUTPUT/"final_heldout_evaluation_metadata.sha256",(digest(raw)+"\n").encode("ascii"))
        print("\nFINAL HELD-OUT MORTALITY METRICS")
        print("Mortality cases:",report["test_mortality_cases"],"| Prevalence:",point["observed_mortality_rate"])
        for k,v in point.items():
            print(k,":",v,"| 95% CI:",ci[k]["ci95_percentile"] if k in ci else "not estimated")
        print("Actual fitted classifier hyperparameters:",json.dumps(report["classifier_hyperparameters"],sort_keys=True))
        print("Saved aggregate results:",OUTPUT)
        print("Metadata SHA256:",digest(raw))
        print("FINAL LOCKED HELD-OUT MORTALITY EVALUATION COMPLETED")
        print("No patient-level records or predictions saved. No retraining or threshold change. Research use only.")
    except BaseException as exc:
        try:
            write_new(OUTPUT/"run_incomplete.json",json_bytes({"status":"incomplete","failure_category":type(exc).__name__,"stopped_at_utc":utc()}))
        except OSError:
            pass
        print("Evaluation incomplete. Preserve run marker; do not silently rerun or tune. Failure category:",type(exc).__name__)
        raise SystemExit(1) from None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only",action="store_true")
    parser.add_argument("--confirm-local-research-use",action="store_true")
    args=parser.parse_args()
    try:
        if args.preflight_only:
            preflight()
        else:
            require(args.confirm_local_research_use,"Confirm authorization and local handling before accessing test data.")
            run()
    except Exception as exc:
        print("Evaluation blocked:",type(exc).__name__)
        if isinstance(exc,EvaluationError): print(str(exc))
        raise SystemExit(1) from None

if __name__=="__main__":
    main()
