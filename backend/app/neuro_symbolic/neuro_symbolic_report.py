"""Deterministic research report from verified structured claims only.

No new medical claims, model calls, causal reasoning or patient identifiers.
"""
from . import config as c
from .schemas import EvidenceIntegrityError, canonical_json
from .correction_agent import CorrectionAttempt, MAX_CORRECTIONS
from .prompt_templates import required_evidence_ids, PROMPT_VERSION, build_draft_prompt
from .generation_schema import parse_claim_draft, DraftFormatError
from .correction_prompts import CORRECTION_PROMPT_VERSION, build_correction_prompt
from .symbolic_rules import RULESET_VERSION, check_claim
from .evidence_retrieval import LIMITATIONS

REPORT_SCHEMA_VERSION = "ns-report-1.0.0-dev"


def render_verified_report(packet, attempts, status):
    """Final delivery gate; verify evidence/attempt linkage and claim contract.

    The graph is the trusted in-process caller. Hashes are not authentication.
    No deterministic replacement of any generated claim.
    """
    if (status not in ("verified_initial", "corrected") or not attempts
        or len(attempts) > 1 + MAX_CORRECTIONS
        or (status == "verified_initial") != (len(attempts) == 1)):
        raise EvidenceIntegrityError("Invalid eligible delivery state.")
    required = list(required_evidence_ids(packet))
    for index, row in enumerate(attempts):
        if not isinstance(row, CorrectionAttempt) or row.index != index:
            raise EvidenceIntegrityError("Invalid attempt chain.")
        draft, audit = row.draft, row.audit.to_dict()
        previous_sha = attempts[index-1].draft.draft_sha256 if index else None
        if (row.previous_draft_sha256 != previous_sha
            or draft.packet_sha256 != packet.sha256
            or draft.model_digest != c.OLLAMA_MODEL_DIGEST
            or audit["packet_sha256"] != packet.sha256
            or audit["draft_sha256"] != draft.draft_sha256
            or audit["ruleset_version"] != RULESET_VERSION
            or audit["required_ids"] != required
            or draft.server_version != attempts[0].draft.server_version):
            raise EvidenceIntegrityError("Draft/audit chain mismatch.")
        if index == 0:
            _, expected_sha = build_draft_prompt(packet)
            if draft.prompt_version != PROMPT_VERSION or draft.prompt_sha256 != expected_sha:
                raise EvidenceIntegrityError("Invalid initial prompt.")
        if index > 0:
            # Bind each revision to the exact prior audit, not to a fabricated
            # initial-prompt hash. The correction prompt excludes audit timing.
            _, expected_sha = build_correction_prompt(packet, attempts[index-1].audit,index)
            if (draft.prompt_version != CORRECTION_PROMPT_VERSION
                or draft.prompt_sha256 != expected_sha):
                raise EvidenceIntegrityError("Invalid correction prompt linkage.")
        if index < len(attempts)-1 and row.audit.verified:
            raise EvidenceIntegrityError("Correction continued after verification.")
    last = attempts[-1]
    a = last.audit.to_dict()
    if (not last.audit.verified or a["verified"] is not True
        or a["claim_violation_rate"] != 0
        or a["evidence_traceability_rate"] != 1
        or a["supported_required_coverage"] != 1
        or a["claim_violations"] or a["report_violations"]
        or last.draft.status != "draft_generated"):
        raise EvidenceIntegrityError("No fully verified draft available.")
    try:
        if canonical_json(parse_claim_draft(last.draft.raw_response)) != last.draft.parsed_canonical:
            raise EvidenceIntegrityError("Final draft raw/parsed mismatch.")
    except DraftFormatError:
        raise EvidenceIntegrityError("Final draft no longer parses.") from None
    claims = last.draft.claims
    if not isinstance(claims,list) or len(claims) != len(required):
        raise EvidenceIntegrityError("Inconsistent verified claim list.")
    by_id = {claim["evidence_id"]:claim for claim in claims}
    if set(by_id) != set(required) or len(by_id) != len(claims):
        raise EvidenceIntegrityError("Incomplete or duplicate verified claims.")
    facts = {f["evidence_id"]:f for f in packet.llm_payload()["facts"]}
    # Defense-in-depth at delivery: same deterministic claim rules, not
    # independent clinical validation and not another LLM/model inference.
    if any(check_claim(by_id[eid], facts[eid], c.THRESHOLD) for eid in required):
        raise EvidenceIntegrityError("Verified claim content changed.")
    ordered = [by_id[eid] for eid in required]
    core = {cl["kind"]:cl for cl in ordered[:6]}
    probability = core["mortality_probability"]["value"]
    threshold = core["decision_threshold"]["value"]
    klass = core["predicted_class"]["value"]
    relation = "at or above" if klass == 1 else "below"
    interpretation = (
        f"The locked, uncalibrated research model estimates in-hospital mortality "
        f"probability at {100*probability:.2f}%, {relation} its locked classification "
        f"threshold of {100*threshold:.2f}% (class {klass}). "
        f"{core['missing_feature_count']['value']} of 11 model inputs are missing. "
        "Rounded percentages are for display only. The model output does not establish "
        "a diagnosis, observed outcome or treatment recommendation."
    )
    return canonical_json({
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "report_title": "Evidence-linked ICU mortality research report",
        "research_only": True,
        "verification_status": status,
        "model_version": c.MODEL_IDENTITY["model_version"],
        "experiment_id": c.MODEL_IDENTITY["experiment_id"],
        "ruleset_version": RULESET_VERSION,
        "correction_attempts": len(attempts)-1,
        "interpretation": interpretation,
        "claims": ordered,
        "limitations": list(LIMITATIONS),
        "disclaimer": "Research use only. Not validated for clinical deployment or decision-making.",
    })
