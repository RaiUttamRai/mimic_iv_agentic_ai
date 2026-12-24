"""Aggregate-only analysis of matched cases; no IDs or raw text persisted."""
from dataclasses import dataclass
import math
import random
import statistics

from .study_scoring import Score,score_draft,verify_scorer_agreement

ARMS = ("neural_only","verification_only","verification_correction")
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 7301


@dataclass(frozen=True)
class Arm:
    candidate: Score | None
    delivered: bool
    seconds: float

    @property
    def compliant_delivery(self):
        return self.delivered and self.candidate is not None and self.candidate.complete

    @property
    def effective_coverage(self):
        return (self.candidate.compliant_required/self.candidate.required
                if self.delivered and self.candidate is not None else 0.0)


def matched_arms(result):
    """All three arms share the exact initial generation. No extra LLM call."""
    first=score_draft(result.packet,result.initial_draft)
    scores=[verify_scorer_agreement(result.packet,a) for a in result.attempts]
    if result.attempts and result.attempts[0].draft != result.initial_draft:
        raise ValueError("Initial draft changed across arms.")
    final=scores[-1] if scores else first
    first_verified=bool(result.attempts and result.attempts[0].audit.verified
                        and result.stop_reason not in ("session_mismatch",
                                                      "delivery_gate_failed",
                                                      "inconsistent_terminal_state"))
    # A verified initial report must also pass the graph delivery gate.
    if first_verified and result.status != "verified_initial":
        raise ValueError("Verified initial draft did not reach delivery.")
    report=result.report
    delivered=report is not None
    if delivered != (result.status in ("verified_initial","corrected")):
        raise ValueError("Inconsistent final delivery state.")
    if delivered and (final is None or not final.complete):
        raise ValueError("Independent scorer found an unsafe verified delivery.")
    if delivered:
        claims=result.attempts[-1].draft.claims
        by_id={cl["evidence_id"]:cl for cl in claims}
        report_claims=report.get("claims")
        if (report.get("research_only") is not True or not isinstance(report_claims,list)
            or len(report_claims)!=len(claims)
            or {cl["evidence_id"]:cl for cl in report_claims}!=by_id):
            raise ValueError("Rendered report differs from its audited claims.")
    stages=dict(result.stage_seconds)
    base=stages.get("evidence_retrieval",0)+stages.get("neural_generation",0)
    verify=base+stages.get("symbolic_verification",0)
    if first_verified:
        verify += stages.get("delivery_gate",0)
    return {
        ARMS[0]:Arm(first,first is not None,base),  # hypothetical parseable draft issuance
        ARMS[1]:Arm(first,first_verified,verify),
        ARMS[2]:Arm(final,delivered,result.workflow_wall_seconds),
    }


def _ratio(a,b):
    return a/b if b else None


def _wilson(k,n):
    if not n:
        return None
    p=k/n
    z=1.959963984540054
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [max(0.0,center-half),min(1.0,center+half)]


def _claims_summary(scores):
    claims=sum(s.claims for s in scores)
    return {
        "assessable_drafts":len(scores),"parsed_claims":claims,
        "violating_claims":sum(s.violating for s in scores),
        "claim_violation_rate":_ratio(sum(s.violating for s in scores),claims),
        "strict_evidence_traceability_rate":_ratio(sum(s.supported for s in scores),claims),
        "known_citation_rate":_ratio(sum(s.known_citations for s in scores),claims),
        "explicit_contradiction_rate":_ratio(sum(s.contradictory for s in scores),claims),
        "missing_field_claim_rate":_ratio(sum(s.missing_field_claims for s in scores),claims),
        "raw_required_coverage_micro":_ratio(sum(s.cited_required for s in scores),sum(s.required for s in scores)),
        "supported_required_coverage_micro":_ratio(sum(s.compliant_required for s in scores),sum(s.required for s in scores)),
    }


def summarize_arm(rows):
    n=len(rows)
    issued=sum(r.delivered for r in rows)
    good=sum(r.compliant_delivery for r in rows)
    return {
        "cases":n,"issued":issued,"issued_rate":_ratio(issued,n),
        "unassessable_candidate_count":sum(r.candidate is None for r in rows),
        "issued_empty_draft_count":sum(r.delivered and r.candidate is not None and r.candidate.claims==0 for r in rows),
        "non_delivery_count":n-issued,"non_delivery_rate":_ratio(n-issued,n),
        "non_delivery_rate_ci95_wilson":_wilson(n-issued,n),
        "compliant_deliveries":good,"compliant_delivery_rate":_ratio(good,n),
        "compliant_delivery_rate_ci95_wilson":_wilson(good,n),
        "noncompliant_deliveries":issued-good,
        "noncompliant_delivery_rate":_ratio(issued-good,n),
        "noncompliant_delivery_rate_ci95_wilson":_wilson(issued-good,n),
        "effective_supported_coverage_all_cases":statistics.mean(r.effective_coverage for r in rows) if n else None,
        "candidate_metrics":_claims_summary([r.candidate for r in rows if r.candidate is not None]),
        "issued_claim_metrics":_claims_summary([r.candidate for r in rows if r.delivered and r.candidate is not None]),
        "mean_seconds":statistics.mean(r.seconds for r in rows) if n else None,
        "median_seconds":statistics.median(r.seconds for r in rows) if n else None,
    }


def _percentile(values,p):
    xs=sorted(values)
    index=(len(xs)-1)*p
    lower=int(index)
    return xs[lower]+(index-lower)*(xs[min(lower+1,len(xs)-1)]-xs[lower])


def paired_difference(a,b):
    """b minus a: bootstrap resamples complete paired patient records."""
    if not a or len(a)!=len(b):
        raise ValueError("Paired samples must have equal nonzero size.")
    n=len(a)
    diff=[y-x for x,y in zip(a,b)]
    rng=random.Random(BOOTSTRAP_SEED)
    draws=[sum(diff[rng.randrange(n)] for _ in range(n))/n for __ in range(BOOTSTRAP_REPS)]
    return {"difference_b_minus_a":statistics.mean(diff),
            "ci95_paired_percentile":[_percentile(draws,.025),_percentile(draws,.975)]}



def _claim_pairs(rows,field,issued=False):
    return [(getattr(r.candidate,field),r.candidate.claims)
            if r.candidate is not None and (r.delivered or not issued) else (0,0)
            for r in rows]


def paired_micro_difference(a,b):
    """Patient-level paired bootstrap for conditional claim-rate differences."""
    if not a or len(a)!=len(b):
        raise ValueError("Mismatched paired micro data.")
    n=len(a)
    aa=_ratio(sum(x[0] for x in a),sum(x[1] for x in a))
    bb=_ratio(sum(x[0] for x in b),sum(x[1] for x in b))
    if aa is None or bb is None:
        return {"difference_b_minus_a":None,"ci95_paired_percentile":None,"valid_bootstrap_draws":0}
    rng=random.Random(BOOTSTRAP_SEED)
    draws=[]
    for _ in range(BOOTSTRAP_REPS):
        anum=aden=bnum=bden=0
        for __ in range(n):
            i=rng.randrange(n)
            anum+=a[i][0]; aden+=a[i][1]
            bnum+=b[i][0]; bden+=b[i][1]
        if aden and bden:
            draws.append(bnum/bden-anum/aden)
    # Report how many paired resamples had defined rates, not zero-fill.
    return {"difference_b_minus_a":bb-aa,
            "ci95_paired_percentile":[_percentile(draws,.025),_percentile(draws,.975)] if draws else None,
            "valid_bootstrap_draws":len(draws)}

def exact_mcnemar(a,b):
    improved=sum(not x and y for x,y in zip(a,b))
    worsened=sum(x and not y for x,y in zip(a,b))
    n=improved+worsened
    p=min(1.0,2*sum(math.comb(n,k) for k in range(min(improved,worsened)+1))/2**n) if n else 1.0
    return {"improved":improved,"worsened":worsened,"exact_two_sided_p":p}


def summarize_study(records):
    if not records:
        raise ValueError("Empty study.")
    groups={arm:[r[arm] for r in records] for arm in ARMS}
    summary={arm:summarize_arm(rows) for arm,rows in groups.items()}
    comparisons={}
    for a,b in ((ARMS[0],ARMS[1]),(ARMS[1],ARMS[2]),(ARMS[0],ARMS[2])):
        left,right=groups[a],groups[b]
        l=[x.compliant_delivery for x in left]
        r=[x.compliant_delivery for x in right]
        comparisons[a+"__vs__"+b]={
            "compliant_delivery":paired_difference(l,r),
            "compliant_delivery_mcnemar":exact_mcnemar(l,r),
            "effective_supported_coverage":paired_difference([x.effective_coverage for x in left],[x.effective_coverage for x in right]),
            "seconds":paired_difference([x.seconds for x in left],[x.seconds for x in right]),
            "candidate_claim_violation_rate":paired_micro_difference(_claim_pairs(left,"violating"),_claim_pairs(right,"violating")),
            "candidate_strict_traceability":paired_micro_difference(_claim_pairs(left,"supported"),_claim_pairs(right,"supported")),
            "issued_claim_violation_rate_descriptive":paired_micro_difference(_claim_pairs(left,"violating",True),_claim_pairs(right,"violating",True)),
            "issued_strict_traceability_descriptive":paired_micro_difference(_claim_pairs(left,"supported",True),_claim_pairs(right,"supported",True)),
        }
    return {"arms":summary,"paired_comparisons":comparisons,
            "primary_comparison":"verification_only__vs__verification_correction",
            "primary_endpoint":"compliant_delivery_rate",
            "bootstrap_reps":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED}
