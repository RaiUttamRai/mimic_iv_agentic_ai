"""Separate semantic endpoint scorer for the frozen structured-claim study.

Shares the typed JSON parser (syntax contract), but neither calls nor imports
the symbolic verifier/rules. This is independent code, not independent
clinical ground truth or free-text hallucination assessment.
"""
from collections import Counter
from dataclasses import dataclass
import math

from .generation_schema import parse_claim_draft, DraftFormatError

SCORER_VERSION = "ns-study-scorer-1.0.0"
FIELDS = {"evidence_id","kind","value","feature","unit","direction","is_missing"}
CORE = ("mortality_probability","decision_threshold","predicted_class",
        "shap_baseline","missing_feature_count","observation_window")
INTEGER_KINDS = {"predicted_class","missing_feature_count","observation_window"}


@dataclass(frozen=True)
class Score:
    claims: int
    violating: int
    supported: int
    known_citations: int
    contradictory: int
    missing_field_claims: int
    required: int
    cited_required: int
    compliant_required: int

    @property
    def complete(self):
        return self.violating == 0 and self.compliant_required == self.required


def required_ids(facts):
    # The same prespecified coverage rubric, independently implemented.
    chosen = []
    for kind in CORE:
        hits = [f for f in facts if f["kind"] == kind]
        if len(hits) != 1:
            raise ValueError("Study evidence core incomplete.")
        chosen.append(hits[0]["evidence_id"])
    shap = [f for f in facts if f["kind"] == "shap_contribution"]
    measurements = {f["feature"]:f["evidence_id"] for f in facts
                    if f["kind"] == "feature_measurement"}
    if len(shap) != 11 or len(measurements) != 11:
        raise ValueError("Study evidence features incomplete.")
    selected = sorted(shap,key=lambda f:(-abs(f["value"]),f["feature"]))[:3]
    chosen.extend(f["evidence_id"] for f in selected)
    chosen.extend(measurements[f["feature"]] for f in selected)
    chosen.extend(f["evidence_id"] for f in facts if f["kind"] == "data_quality_warning")
    if len(set(chosen)) != len(chosen):
        raise ValueError("Study evidence IDs duplicate.")
    return chosen


def _number(x):
    try:
        return type(x) in (float,int) and math.isfinite(x)
    except OverflowError:
        return False


def _same_value(kind,actual,expected,threshold):
    if expected is None or type(expected) in (str,bool):
        return type(actual) is type(expected) and actual == expected
    if kind in INTEGER_KINDS:
        return type(actual) is int and actual == expected
    if not _number(actual) or not _number(expected):
        return False
    if kind == "decision_threshold":
        return actual == expected
    if kind in ("mortality_probability","shap_baseline"):
        return (0 <= actual <= 1 and abs(actual-expected) <= 1e-8
                and (kind != "mortality_probability"
                     or (actual >= threshold) == (expected >= threshold)))
    if kind == "shap_contribution":
        return ((actual > 0,actual < 0) == (expected > 0,expected < 0)
                and abs(actual-expected) <= 1e-6)
    return kind == "feature_measurement" and abs(actual-expected) <= 1e-6


def score_claims(packet,claims):
    facts = packet.llm_payload()["facts"]
    by_id = {f["evidence_id"]:f for f in facts}
    if len(by_id) != len(facts):
        raise ValueError("Duplicate evidence IDs.")
    required = set(required_ids(facts))
    threshold = next(f["value"] for f in facts if f["kind"] == "decision_threshold")
    counts = Counter(cl["evidence_id"] for cl in claims)
    supported=known=contradictory=missing=violating=0
    compliant = set()
    for claim in claims:
        eid=claim["evidence_id"]
        if eid not in by_id:
            violating += 1
            continue
        known += 1
        fact=by_id[eid]
        expected={k:v for k,v in fact.items() if k in FIELDS}
        omitted = set(expected)-set(claim)
        extra = set(claim)-set(expected)
        wrong = not _same_value(fact["kind"],claim["value"],fact["value"],threshold)
        for key in (set(expected)&set(claim))-{"value","evidence_id"}:
            wrong = wrong or type(claim[key]) is not type(expected[key]) or claim[key] != expected[key]
        contradictory += int(wrong)
        missing += int(bool(omitted))
        agrees = not (omitted or extra or wrong)
        supported += int(agrees)
        valid = agrees and counts[eid]==1 and eid in required
        violating += int(not valid)
        if valid:
            compliant.add(eid)
    return Score(len(claims),violating,supported,known,contradictory,missing,
                 len(required),len(set(counts)&required),len(compliant))


def score_draft(packet,draft):
    """None is unassessable; do not turn malformed output into 0 violations."""
    if packet is None or draft is None or draft.status != "draft_generated":
        return None
    try:
        parsed = parse_claim_draft(draft.raw_response)
    except DraftFormatError:
        return None
    return score_claims(packet,parsed["claims"])


def verify_scorer_agreement(packet,attempt):
    """Fail on implementation disagreement for parseable, provenance-valid audits."""
    score=score_draft(packet,attempt.draft)
    a=attempt.audit.to_dict()
    if a["status"] in ("verified","rejected"):
        if score is None or (score.claims,score.violating,score.supported,score.required,
                score.complete) != (a["claim_count"],a["violating_claim_count"],
                a["supported_claim_count"],a["required_count"],a["verified"]):
            raise ValueError("Independent scorer disagrees with the operational audit.")
        if score.compliant_required / score.required != a["supported_required_coverage"]:
            raise ValueError("Independent scorer coverage disagreement.")
        if score.cited_required / score.required != a["raw_required_coverage"]:
            raise ValueError("Independent scorer citation coverage disagreement.")
    return score
