"""Phase 10.9.4/10.9.5: fail-closed symbolic audit of a bound draft.

No inference, correction, retries, database access or persistence.
"""
from collections import Counter
from dataclasses import dataclass
import time

from . import config as c
from .schemas import EvidencePacket, EvidenceIntegrityError, canonical_json, strict_loads
from .generation_schema import NeuralDraft, DraftFormatError, parse_claim_draft
from .prompt_templates import required_evidence_ids, build_draft_prompt, PROMPT_VERSION
from .neural_agent import DRAFT_OPTIONS
from .symbolic_rules import RULESET_VERSION, RULES, project_fact, check_claim


@dataclass(frozen=True)
class VerificationResult:
    _canonical: str

    def to_dict(self):
        return strict_loads(self._canonical)

    @property
    def verified(self):
        return self.to_dict()["status"] == "verified"


def verify_draft(packet, draft):
    """Public initial-draft verifier; previous contract is unchanged."""
    return _verify_bound_draft(packet, draft)


def _verify_bound_draft(packet, draft, *, correction_prompt_sha=None,
                        correction_prompt_version=None):
    """Internal audit of initial or correction draft, never edit the input.

    Correction caller must construct the prompt from trusted packet + audit
    and supply its computed hash/version. Public initial verifier cannot
    accept a correction draft as an initial draft.

    Only trusted in-process evidence packets and NeuralDrafts are accepted.
    Fingerprints bind objects; they are not cryptographic authentication.
    """
    start = time.perf_counter()
    if not isinstance(packet, EvidencePacket) or not isinstance(draft, NeuralDraft):
        raise EvidenceIntegrityError("Trusted EvidencePacket and NeuralDraft required.")
    try:
        source = packet.to_dict()
        if (source.get("source") != "verified_v3_1_report"
            or source.get("research_only") is not True
            or source.get("input_mode") != "manual"
            or source.get("schema_version") != c.EVIDENCE_SCHEMA_VERSION
            or source["provenance"]["model"] != dict(c.MODEL_IDENTITY)
            or source["provenance"]["reference"] != dict(c.REFERENCE_IDENTITY)):
            raise EvidenceIntegrityError("Untrusted evidence provenance.")
        required = required_evidence_ids(packet)
        facts = source["facts"]
        by_id = {fact["evidence_id"]: fact for fact in facts}
        if len(by_id) != len(facts):
            raise EvidenceIntegrityError("Duplicate trusted evidence IDs.")
        _, prompt_hash = build_draft_prompt(packet)
        prompt_version = PROMPT_VERSION
        if correction_prompt_sha is not None:
            if (not isinstance(correction_prompt_sha, str)
                or len(correction_prompt_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in correction_prompt_sha)
                or not isinstance(correction_prompt_version, str)
                or not correction_prompt_version.startswith("ns-correction-")):
                raise EvidenceIntegrityError("Invalid internal correction prompt binding.")
            prompt_hash = correction_prompt_sha
            prompt_version = correction_prompt_version
        elif correction_prompt_version is not None:
            raise EvidenceIntegrityError("Incomplete internal correction prompt binding.")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        if isinstance(exc, EvidenceIntegrityError):
            raise
        raise EvidenceIntegrityError("Malformed trusted evidence.") from None

    result = {
        "ruleset_version": RULESET_VERSION, "research_only": True,
        "packet_sha256": packet.sha256, "draft_sha256": None,
        "draft_status": draft.status, "status": None,
        "required_ids": list(required), "required_count": len(required),
        "claim_count": None, "violating_claim_count": None,
        "supported_claim_count": None, "claim_violation_rate": None,
        "evidence_traceability_rate": None, "raw_required_coverage": None,
        "supported_required_coverage": None, "covered_required_ids": None,
        "missing_required_ids": None, "unsupported_required_ids": None,
        "order_matches_prompt": None,
        "claim_violations": [], "report_violations": [],
        "verified": False, "verifier_wall_seconds": None,
    }

    def finish(status, report_rule=None, detail=None):
        result["status"] = status
        result["verified"] = status == "verified"
        if report_rule:
            result["report_violations"].append({
                "rule_id": report_rule, "name": RULES[report_rule], "detail": detail})
        result["verifier_wall_seconds"] = time.perf_counter() - start
        return VerificationResult(canonical_json(result))

    try:
        result["draft_sha256"] = draft.draft_sha256
        if (draft.packet_sha256 != packet.sha256 or draft.prompt_sha256 != prompt_hash
            or draft.prompt_version != prompt_version
            or draft.model_digest != c.OLLAMA_MODEL_DIGEST
            or strict_loads(draft.options_canonical) != DRAFT_OPTIONS):
            return finish("integrity_failed", "R01", "draft provenance mismatch")
        if draft.status == "generation_failed":
            if draft.parsed_canonical is not None or not draft.error_code:
                return finish("integrity_failed", "R01", "inconsistent failure state")
            return finish("generation_failed", "R04", draft.error_code)
        try:
            parsed = parse_claim_draft(draft.raw_response)
        except DraftFormatError as exc:
            if (draft.status != "invalid_format" or draft.parsed_canonical is not None
                or draft.error_code != str(exc)):
                return finish("integrity_failed", "R01", "inconsistent parser state")
            return finish("invalid_format", "R02", str(exc))
        if (draft.status != "draft_generated" or draft.error_code is not None
            or canonical_json(parsed) != draft.parsed_canonical):
            return finish("integrity_failed", "R01", "raw/parsed draft mismatch")
    except (TypeError, ValueError, KeyError, OverflowError, AttributeError):
        return finish("integrity_failed", "R01", "malformed draft metadata")

    claims = parsed["claims"]
    ids = [claim["evidence_id"] for claim in claims]
    counts = Counter(ids)
    required_set = set(required)
    covered = required_set.intersection(ids)
    compliant = set()
    violating_count = supported_count = 0
    for index, claim in enumerate(claims):
        evidence_id = claim["evidence_id"]
        fact = by_id.get(evidence_id)
        semantic = check_claim(claim, fact, c.THRESHOLD)
        # Full evidence agreement includes all required semantic fields.
        supported_count += int(not semantic)
        issues = list(semantic)
        if counts[evidence_id] > 1:
            issues.append(("S10", "evidence_id"))
        if fact is not None and evidence_id not in required_set:
            issues.append(("S11", "evidence_id"))
        if not issues:
            compliant.add(evidence_id)
        else:
            violating_count += 1
        for rule_id, field in issues:
            row = {"claim_index": index, "evidence_id": evidence_id,
                   "rule_id": rule_id, "name": RULES[rule_id], "field": field}
            # Correction can use the expected projection later; never print
            # real patient values in aggregate logs.
            if fact is not None:
                expected = project_fact(fact)
                if field in expected:
                    row["expected"] = expected[field]
            if field in claim:
                row["observed"] = claim[field]
            result["claim_violations"].append(row)

    result.update({
        "claim_count": len(claims), "violating_claim_count": violating_count,
        "supported_claim_count": supported_count,
        "claim_violation_rate": violating_count / len(claims) if claims else None,
        "evidence_traceability_rate": supported_count / len(claims) if claims else None,
        "raw_required_coverage": len(covered) / len(required),
        "supported_required_coverage": len(compliant & required_set) / len(required),
        "covered_required_ids": [eid for eid in required if eid in covered],
        "missing_required_ids": [eid for eid in required if eid not in covered],
        "unsupported_required_ids": [eid for eid in required if eid not in compliant],
        # Order is a descriptive format check, not factual agreement.
        "order_matches_prompt": ids == list(required),
    })
    incomplete = result["supported_required_coverage"] != 1.0
    if incomplete:
        result["report_violations"].append({
            "rule_id": "R03", "name": RULES["R03"],
            "detail": "not all required evidence has exactly one compliant claim"})
    return finish("rejected" if violating_count or incomplete else "verified")


class SymbolicVerificationAgent:
    """Stateless adapter for the later workflow."""
    def verify(self, packet, draft):
        return verify_draft(packet, draft)
