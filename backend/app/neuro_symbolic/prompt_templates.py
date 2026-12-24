"""Versioned, evidence-grounded structured draft prompt (development only)."""
import hashlib
from .schemas import EvidencePacket, canonical_json, EvidenceIntegrityError

PROMPT_VERSION = "ns-draft-1.0.0"
TOP_K = 3
CORE_KINDS = ("mortality_probability", "decision_threshold", "predicted_class",
              "shap_baseline", "missing_feature_count", "observation_window")

# Every claim is a structured assertion, not free prose. Final text will be
# rendered deterministically from verified claims later.
INSTRUCTIONS = """You are drafting a RESEARCH-ONLY explanation for a fixed ICU mortality model.
You are not making a diagnosis or a clinical decision. Use ONLY the facts supplied.
Return exactly one JSON object {"claims":[...]} and no other text.
Each claim must have evidence_id, kind, and value. Copy these from the cited fact.
If present on the fact, also copy feature, unit, direction, and is_missing.
Do not copy other fact keys. A missing measurement has value null, never zero or an invented value.
Use the supplied numeric value and unit exactly; probabilities are fractions 0-1 and SHAP contributions
are percentage points, not mortality percentages or causal effects.
Include exactly one claim for each REQUIRED evidence ID listed below, in the given order.
Do not include other claims, new diagnoses, treatment recommendations, outcomes, or uncited assertions.
Only the structured assertions will be assessed; no narrative fields.
Example format (invented format example, NOT patient evidence):
{"claims":[{"evidence_id":"EXX","kind":"feature_measurement","value":12,"feature":"example","unit":"example_unit","is_missing":false}]}
"""

def required_evidence_ids(packet):
    """Fixed, model-independent coverage rubric; do not adapt to draft success."""
    if not isinstance(packet, EvidencePacket):
        raise EvidenceIntegrityError("A trusted evidence packet is required.")
    payload = packet.llm_payload()
    facts = payload["facts"]
    by_kind = {}
    for fact in facts:
        by_kind.setdefault(fact["kind"], []).append(fact)
    required=[]
    for kind in CORE_KINDS:
        rows=by_kind.get(kind, [])
        if len(rows)!=1:
            raise EvidenceIntegrityError("Missing or duplicate core evidence.")
        required.append(rows[0]["evidence_id"])
    grouped=by_kind.get("shap_contribution", [])
    measurements={r["feature"]:r for r in by_kind.get("feature_measurement", [])}
    if len(grouped)!=11 or len(measurements)!=11:
        raise EvidenceIntegrityError("Incomplete measurement or SHAP evidence.")
    strongest=sorted(grouped,key=lambda f:(-abs(f["value"]), f["feature"]))[:TOP_K]
    required.extend(f["evidence_id"] for f in strongest)
    required.extend(measurements[f["feature"]]["evidence_id"] for f in strongest)
    required.extend(f["evidence_id"] for f in by_kind.get("data_quality_warning", []))
    if len(set(required)) != len(required):
        raise EvidenceIntegrityError("Duplicated required evidence.")
    return tuple(required)


def build_draft_prompt(packet):
    required=required_evidence_ids(packet)
    # Do not send packet hash/model digests or identifiers. Keep all 28+ facts,
    # but expose only fields that the claim language can express.
    allowed=("evidence_id","kind","value","feature","unit","direction","is_missing")
    facts=[{key:f[key] for key in allowed if key in f}
           for f in packet.llm_payload()["facts"]]
    prompt = (INSTRUCTIONS + "\nREQUIRED evidence IDs: " + canonical_json(list(required)) +
              "\nFACTS: " + canonical_json(facts) + "\nReturn the JSON object now.")
    return prompt, hashlib.sha256(prompt.encode("utf-8")).hexdigest()
