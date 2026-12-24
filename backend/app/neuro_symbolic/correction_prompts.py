"""Development-only bounded regeneration prompt with symbolic feedback.

No free text from an untrusted previous generation is inserted. The only
evidence provided is the projection of the already-required facts.
"""
from collections import Counter
import hashlib

from .schemas import EvidenceIntegrityError, canonical_json
from .prompt_templates import required_evidence_ids
from .symbolic_rules import RULES, CLAIM_FIELDS, project_fact
from .verification_agent import VerificationResult

CORRECTION_PROMPT_VERSION = "ns-correction-1.0.0-dev"
MAX_CORRECTIONS = 2


def build_correction_prompt(packet, audit, attempt):
    if type(attempt) is not int or not 1 <= attempt <= MAX_CORRECTIONS:
        raise ValueError("Correction attempt exceeds the fixed budget.")
    if not isinstance(audit, VerificationResult):
        raise EvidenceIntegrityError("Trusted verifier output required.")
    report = audit.to_dict()
    required = required_evidence_ids(packet)
    if (report["packet_sha256"] != packet.sha256 or report["required_ids"] != list(required)
        or report["status"] not in ("rejected", "invalid_format", "generation_failed")):
        raise EvidenceIntegrityError("Correction feedback is not bound to this packet.")
    facts = {f["evidence_id"]: project_fact(f) for f in packet.llm_payload()["facts"]}
    per_id = {}
    for v in report["claim_violations"]:
        if (v["evidence_id"] in required and v["rule_id"] in RULES
            and v["field"] in CLAIM_FIELDS):
            per_id.setdefault(v["evidence_id"], set()).add(v["rule_id"] + ":" + v["field"])
    # Only fixed rule codes, counts, trusted required IDs and field names.
    # Never embed raw previous text, fabricated IDs, observed values or hashes.
    feedback = {
        "previous_status": report["status"],
        "claim_rule_counts": dict(Counter(v["rule_id"] for v in report["claim_violations"] if v["rule_id"] in RULES)),
        "report_rule_codes": sorted({v["rule_id"] for v in report["report_violations"] if v["rule_id"] in RULES}),
        "missing_required_ids": [eid for eid in required if eid in (report["missing_required_ids"] or [])],
        "unsupported_required_ids": [eid for eid in required if eid in (report["unsupported_required_ids"] or [])],
        "field_errors": {eid: sorted(per_id[eid]) for eid in required if eid in per_id},
    }
    # Same task and exact coverage rubric as initial draft; subset of the already
    # available evidence, not extra facts. This is full LLM regeneration, not a
    # deterministic code-written answer or an arbitrary free-text correction.
    prompt = (
        "RESEARCH-ONLY structured evidence revision, attempt " + str(attempt) + ".\n"
        "The previous draft failed symbolic verification. Regenerate the entire claim list. "
        "The verifier requires every field shown on each required fact, including unit on "
        "scalar facts and feature, direction, is_missing where present. Copy each fact's "
        "keys and values exactly. Do not shorten objects, round numbers, omit null or false, "
        "invent claims, add keys or change evidence IDs. Return one flat JSON object "
        "with exactly the key claims, containing an array of exactly " + str(len(required)) +
        " fact-shaped objects in their supplied order. No nested ID wrappers, prose, "
        "diagnosis, treatment or causal interpretation. Do not copy the feedback into output.\n"
        "Verifier feedback (error codes only): " + canonical_json(feedback) + "\n"
        "REQUIRED FACTS: " + canonical_json([facts[eid] for eid in required]) +
        "\nReturn the complete JSON claims object now."
    )
    return prompt, hashlib.sha256(prompt.encode("utf-8")).hexdigest()
