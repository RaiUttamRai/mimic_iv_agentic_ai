"""Phase 10.9.8: figures/tables from the completed aggregate study.

Only reads already-saved verified aggregate JSON and protocol, not local
patient records or models. Writes fresh figures and results table. This
module is deliberately outside app/neuro_symbolic so the frozen source
inventory is unchanged.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BACKEND=Path(__file__).resolve().parents[1]
STUDY=(BACKEND.parent/"models"/"experiments"/"v3_1"/"v3_1_20261210_233606_6bc720ca"
       /"neuro_symbolic_heldout_study"/"ns-v3.1-holdout-1.0.0")
EXPECTED_PROTOCOL_SHA="2cbf49061f75fc35c12e8de9ad82b7c1138c012a8fd655099b9f6baa10c3ab5f"
EXPECTED_RESULTS_SHA="65e7a77ec8f889af3572208ba0645a84d02fd368f9b7430ff67220ba14bf1fcc"
ARMS=["neural_only","verification_only","verification_correction"]
LABELS=["Neural-only","Verification\nonly","Verification +\ncorrection"]
COLORS=["#64748b","#7c3aed","#0d9488"]

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read_verified(path,sidecar,expected):
    raw=path.read_bytes()
    actual=hashlib.sha256(raw).hexdigest()
    require(actual==expected==sidecar.read_text(encoding="ascii").strip(),"Saved fingerprint mismatch.")
    return json.loads(raw)

def load():
    protocol=read_verified(STUDY/"frozen_protocol.json",STUDY/"frozen_protocol.sha256",EXPECTED_PROTOCOL_SHA)
    results=read_verified(STUDY/"aggregate_heldout_results.json",STUDY/"aggregate_heldout_results.sha256",EXPECTED_RESULTS_SHA)
    require(results["status"]=="completed" and results["sample_size"]==protocol["sample_size"]==100
            and results["protocol_sha256"]==EXPECTED_PROTOCOL_SHA,"Incomplete or mismatched study.")
    return protocol,results

def table_rows(results):
    rows=[]
    for arm,label in zip(ARMS,LABELS):
        x=results["analysis"]["arms"][arm]
        ca=x["candidate_metrics"]; issued=x["issued_claim_metrics"]
        rows.append({
            "configuration":label.replace("\n"," "),"cases":x["cases"],
            "issued":x["issued"],"compliant_deliveries":x["compliant_deliveries"],
            "noncompliant_deliveries":x["noncompliant_deliveries"],"non_delivery_count":x["non_delivery_count"],
            "compliant_delivery_rate":x["compliant_delivery_rate"],
            "compliant_delivery_ci95_lower":x["compliant_delivery_rate_ci95_wilson"][0],
            "compliant_delivery_ci95_upper":x["compliant_delivery_rate_ci95_wilson"][1],
            "effective_supported_coverage_all_cases":x["effective_supported_coverage_all_cases"],
            "candidate_assessable_drafts":ca["assessable_drafts"],
            "candidate_parsed_claims":ca["parsed_claims"],
            "candidate_violating_claims":ca["violating_claims"],
            "candidate_claim_violation_rate":ca["claim_violation_rate"],
            "candidate_strict_evidence_traceability_rate":ca["strict_evidence_traceability_rate"],
            "candidate_explicit_contradiction_rate":ca["explicit_contradiction_rate"],
            "candidate_missing_field_claim_rate":ca["missing_field_claim_rate"],
            "issued_claim_count":issued["parsed_claims"],
            "issued_claim_violation_rate":issued["claim_violation_rate"],
            "issued_strict_evidence_traceability_rate":issued["strict_evidence_traceability_rate"],
            "mean_seconds":x["mean_seconds"],
        })
    return rows

def save_csv(path,rows):
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def plot_results(rows,comparison,out):
    x=np.arange(3)
    fig,ax=plt.subplots(figsize=(8.2,5.1))
    bottom=np.zeros(3)
    for key,lab,col in (("compliant_deliveries","Compliant delivery","#0d9488"),
                        ("noncompliant_deliveries","Noncompliant issuance","#dc2626"),
                        ("non_delivery_count","No delivery","#cbd5e1")):
        vals=np.array([r[key] for r in rows])
        ax.bar(x,vals,bottom=bottom,label=lab,color=col,width=.63)
        for j,v in enumerate(vals):
            if v>=3:
                ax.text(j,bottom[j]+v/2,f"{v}",ha="center",va="center",fontweight="bold",
                        color="#172554" if key=="non_delivery_count" else "white")
        bottom+=vals
    ax.set(xticks=x,xticklabels=LABELS,ylabel="Cases (out of 100)",ylim=(0,113),
           title="Matched held-out report outcomes")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,frameon=False)
    fig.tight_layout(); fig.savefig(out/"report_outcomes.png",dpi=210,bbox_inches="tight");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.6,4.9))
    for ax,fields,labels in (
        (axes[0],["candidate_claim_violation_rate","candidate_strict_evidence_traceability_rate"],["Claim violations","Strict traceability"]),
        (axes[1],["candidate_explicit_contradiction_rate","candidate_missing_field_claim_rate"],["Explicit contradictions","Missing-field claims"])):
        for j,(field,label) in enumerate(zip(fields,labels)):
            vals=[100*r[field] for r in rows]
            bars=ax.bar(x+(j-.5)*.34,vals,.34,label=label,color=["#64748b","#0d9488"][j])
            ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
        ax.set(xticks=x,xticklabels=LABELS,ylim=(0,112),ylabel="Percentage of parsed claims")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=9,frameon=False)
    fig.suptitle("Candidate claim metrics (conditional on parseable drafts)",fontweight="bold")
    fig.text(.5,.01,"Parsed claim counts: 1,194 / 1,194 / 1,222. Claims may have multiple constraints.",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.94]);fig.savefig(out/"candidate_claim_metrics.png",dpi=210,bbox_inches="tight");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9.3,4.7))
    for ax,field,title,unit in ((axes[0],"effective_supported_coverage_all_cases","Effective supported coverage","%"),
                               (axes[1],"mean_seconds","Mean request time","s")):
        vals=[r[field]*(100 if unit=="%" else 1) for r in rows]
        bars=ax.bar(x,vals,.62,color=COLORS)
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set(xticks=x,xticklabels=LABELS,ylabel=unit,title=title,ylim=(0,max(vals)*1.2+1))
    fig.tight_layout();fig.savefig(out/"coverage_and_latency.png",dpi=210,bbox_inches="tight");plt.close(fig)

    fields=["compliant_delivery","effective_supported_coverage","candidate_claim_violation_rate","candidate_strict_traceability"]
    names=["Compliant delivery","Effective supported coverage","Candidate violation rate","Candidate strict traceability"]
    fig,ax=plt.subplots(figsize=(8.3,4.5))
    for i,(field,name) in enumerate(zip(fields,names)):
        r=comparison[field]
        d=100*r["difference_b_minus_a"];lo,hi=[100*v for v in r["ci95_paired_percentile"]]
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt="o",color="#0d9488",capsize=4)
        ax.text(d,i-.23,f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]",ha="center",fontsize=9)
    ax.axvline(0,ls="--",color="#94a3b8")
    ax.set(yticks=np.arange(4),yticklabels=names,xlim=(-100,100),ylim=(-.5,3.5),
           xlabel="Correction minus verification-only (percentage points)",
           title="Paired effects with 95% bootstrap confidence intervals")
    ax.invert_yaxis();fig.tight_layout();fig.savefig(out/"paired_effects.png",dpi=210,bbox_inches="tight");plt.close(fig)


def main():
    _,results=load()
    out=STUDY/"dissertation_figures_v1"
    out.mkdir(exist_ok=False)
    rows=table_rows(results)
    save_csv(out/"comparative_results.csv",rows)
    comparison=results["analysis"]["paired_comparisons"][results["analysis"]["primary_comparison"]]
    plot_results(rows,comparison,out)
    comparison_rows=[]
    for metric,value in comparison.items():
        if isinstance(value,dict) and "difference_b_minus_a" in value:
            ci=value["ci95_paired_percentile"]
            comparison_rows.append({"metric":metric,"paired_difference":value["difference_b_minus_a"],
                                    "ci95_lower":ci[0] if ci else None,"ci95_upper":ci[1] if ci else None})
    save_csv(out/"paired_primary_comparison.csv",comparison_rows)
    print("Verified completed aggregate and frozen protocol: PASSED")
    print("Tables and four figures saved:",out)
    print("No patient-level data, model inference or LLM access. Research use only.")

if __name__=="__main__":
    main()
