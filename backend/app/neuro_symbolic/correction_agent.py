"""Phase 10.9.5: bounded LLM correction and fail-closed abstention.

One initial draft (supplied by caller); at most two revision calls. Every
attempt is retained intact in memory. The generated revision is not accepted
until the same independent symbolic rules verify it. No clinical output,
automatic fallback, model inference, database or persistent reports.
"""
from dataclasses import dataclass
import time

from . import config as c
from .schemas import canonical_json
from .generation_schema import NeuralDraft, DraftFormatError, parse_claim_draft
from .neural_agent import NeuralGenerationAgent, DRAFT_OPTIONS
from .llm_client import LocalLLMError, verify_cloud_disabled_log
from .verification_agent import (VerificationResult, verify_draft, _verify_bound_draft)
from .correction_prompts import (MAX_CORRECTIONS, CORRECTION_PROMPT_VERSION,
                                 build_correction_prompt)


@dataclass(frozen=True)
class CorrectionAttempt:
    index: int  # 0 = initial draft
    previous_draft_sha256: str | None
    draft: NeuralDraft
    audit: VerificationResult

    def summary(self):
        a = self.audit.to_dict()
        return {
            "attempt": self.index,
            "prompt_version": self.draft.prompt_version,
            "draft_status": self.draft.status,
            "verification_status": a["status"],
            "claim_count": a["claim_count"],
            "violating_claim_count": a["violating_claim_count"],
            "claim_violation_rate": a["claim_violation_rate"],
            "evidence_traceability_rate": a["evidence_traceability_rate"],
            "raw_required_coverage": a["raw_required_coverage"],
            "supported_required_coverage": a["supported_required_coverage"],
            "generation_seconds": self.draft.wall_seconds,
            "verification_seconds": a["verifier_wall_seconds"],
        }


@dataclass(frozen=True)
class CorrectionOutcome:
    attempts: tuple[CorrectionAttempt, ...]
    status: str  # verified_initial | corrected | abstained
    stop_reason: str
    wall_seconds: float  # from correction entry; excludes initial generation

    @property
    def delivered_claims(self):
        """No partial or unsupported claims are eligible for delivery."""
        final = self.attempts[-1]
        if self.status not in ("verified_initial", "corrected") or not final.audit.verified:
            return None
        return final.draft.claims

    def summary(self):
        return {
            "status": self.status,
            "stop_reason": self.stop_reason,
            "max_corrections": MAX_CORRECTIONS,
            "correction_attempts": len(self.attempts) - 1,
            "initial_verified": self.attempts[0].audit.verified,
            "final_audit_passed": self.attempts[-1].audit.verified,
            "final_verified": self.delivered_claims is not None,
            "delivered": self.delivered_claims is not None,
            "correction_wall_seconds": self.wall_seconds,
            "total_workflow_seconds_excluding_evidence_retrieval":
                self.attempts[0].draft.wall_seconds + self.wall_seconds,
            "research_only": True,
            "attempts": [a.summary() for a in self.attempts],
        }


def _eligible(draft, audit):
    status = audit.to_dict()["status"]
    if status in ("invalid_format", "rejected"):
        return True
    # A truncated generation may be retried, but transport failure, model
    # mismatch and integrity failure always terminate rather than regenerate.
    return status == "generation_failed" and draft.error_code == "incomplete_generation"


class BoundedCorrectionAgent:
    def __init__(self, neural_agent):
        if not isinstance(neural_agent, NeuralGenerationAgent):
            raise TypeError("Reuse the preflighted local NeuralGenerationAgent.")
        self.neural_agent = neural_agent

    def _preflight(self):
        verify_cloud_disabled_log()
        model = self.neural_agent.transport.verify_model()
        if (model.get("model") != c.OLLAMA_MODEL
            or model.get("digest") != c.OLLAMA_MODEL_DIGEST
            or self.neural_agent.model_digest != c.OLLAMA_MODEL_DIGEST
            or self.neural_agent.transport.version() != self.neural_agent.server_version):
            raise LocalLLMError("Local model or server changed.")

    def _generate_revision(self, packet, prompt, prompt_hash):
        response = self.neural_agent.transport.generate_raw(prompt)
        status, error, parsed = response.status, response.error_code, None
        if status == "completed":
            try:
                parsed = canonical_json(parse_claim_draft(response.raw))
                status = "draft_generated"
            except DraftFormatError as exc:
                status, error = "invalid_format", str(exc)
        return NeuralDraft(packet.sha256, prompt_hash, CORRECTION_PROMPT_VERSION,
                           status, response.raw, parsed, error, response.wall_seconds,
                           canonical_json(response.timing), canonical_json(DRAFT_OPTIONS),
                           self.neural_agent.model_digest, self.neural_agent.server_version)

    def correct(self, packet, initial_draft):
        start = time.perf_counter()
        initial_audit = verify_draft(packet, initial_draft)
        attempts = [CorrectionAttempt(0, None, initial_draft, initial_audit)]

        def finish(status, reason):
            return CorrectionOutcome(tuple(attempts), status, reason, time.perf_counter() - start)

        # Cross-check the initial draft against the same local session.
        if (initial_draft.model_digest != self.neural_agent.model_digest
            or initial_draft.server_version != self.neural_agent.server_version):
            # A session mismatch must not be delivered even if claim content verified.
            return finish("abstained", "session_mismatch")
        if initial_audit.verified:
            return finish("verified_initial", "initial_passed")
        if not _eligible(initial_draft, initial_audit):
            return finish("abstained", "initial_failure_not_correctable")

        for index in range(1, MAX_CORRECTIONS + 1):
            previous = attempts[-1]
            try:
                self._preflight()
            except LocalLLMError:
                return finish("abstained", "local_preflight_failed")
            prompt, prompt_hash = build_correction_prompt(packet, previous.audit, index)
            # Actual response, including malformed or truncated text, is kept.
            # Production DraftTransport returns failures as RawResponse; catch
            # the documented transport exception if it propagates.
            revision_start = time.perf_counter()
            try:
                revision = self._generate_revision(packet, prompt, prompt_hash)
            except LocalLLMError:
                revision = NeuralDraft(packet.sha256, prompt_hash, CORRECTION_PROMPT_VERSION,
                    "generation_failed", None, None, "transport_error",
                    time.perf_counter() - revision_start, "{}",
                    canonical_json(DRAFT_OPTIONS), self.neural_agent.model_digest,
                    self.neural_agent.server_version)
            audited = _verify_bound_draft(packet, revision,
                        correction_prompt_sha=prompt_hash,
                        correction_prompt_version=CORRECTION_PROMPT_VERSION)
            attempts.append(CorrectionAttempt(index, previous.draft.draft_sha256, revision, audited))
            if audited.verified:
                return finish("corrected", "revision_passed")
            if not _eligible(revision, audited):
                return finish("abstained", "revision_failure_not_correctable")
        return finish("abstained", "correction_budget_exhausted")
