"""Phase 10.9.3: preserve an initial neural draft.

Synthetic research inputs only.
No automatic correction, verification, or retries.
"""

from dataclasses import dataclass
import time

from . import config as c

from .schemas import (
    EvidencePacket,
    EvidenceIntegrityError,
    canonical_json,
)

from .llm_client import (
    LocalLLMError,
    OllamaClient,
    verify_cloud_disabled_log,
)

from .generation_schema import (
    NeuralDraft,
    DraftFormatError,
    parse_claim_draft,
)

from .prompt_templates import (
    PROMPT_VERSION,
    build_draft_prompt,
)


# LLM generation configuration
DRAFT_OPTIONS = {
    "temperature": 0.0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 1536,
}


# Raw LLM response schema
@dataclass(frozen=True)
class RawResponse:

    status: str
    raw: str | None
    error_code: str | None
    wall_seconds: float
    timing: dict


# Local neural generation transport
class DraftTransport(OllamaClient):

    def generate_raw(self, prompt):

        if not isinstance(prompt, str) or not prompt.strip():
            raise LocalLLMError("Missing draft prompt.")

        payload = {
            "model": c.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": "10m",
            "options": dict(DRAFT_OPTIONS),
        }

        start = time.perf_counter()

        try:

            reply = self._request(
                "/api/generate",
                payload
            )

        except LocalLLMError:

            return RawResponse(
                "generation_failed",
                None,
                "transport_error",
                time.perf_counter() - start,
                {},
            )

        elapsed = time.perf_counter() - start

        timing = {
            key: reply[key]
            for key in (
                "total_duration",
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
                "prompt_eval_count",
                "eval_count",
            )
            if type(reply.get(key)) is int
            and reply[key] >= 0
        }

        raw = reply.get("response")

        raw = raw if isinstance(raw, str) else None

        if reply.get("model") != c.OLLAMA_MODEL:

            return RawResponse(
                "generation_failed",
                raw,
                "responding_model_mismatch",
                elapsed,
                timing,
            )

        if (
            reply.get("done") is not True
            or reply.get("done_reason") not in (None, "stop")
        ):

            return RawResponse(
                "generation_failed",
                raw,
                "incomplete_generation",
                elapsed,
                timing,
            )

        if raw is None:

            return RawResponse(
                "generation_failed",
                None,
                "missing_response",
                elapsed,
                timing,
            )

        return RawResponse(
            "completed",
            raw,
            None,
            elapsed,
            timing,
        )


# Neural Generation Agent
class NeuralGenerationAgent:

    def __init__(self, transport=None):

        self.transport = (
            transport
            if transport is not None
            else DraftTransport()
        )

        # Verify local-only configuration
        verify_cloud_disabled_log()

        model = self.transport.verify_model()

        # Verify model identity
        if (
            model.get("digest") != c.OLLAMA_MODEL_DIGEST
            or model.get("model") != c.OLLAMA_MODEL
        ):

            raise LocalLLMError(
                "Pinned local model mismatch."
            )

        self.server_version = self.transport.version()
        self.model_digest = model["digest"]

    def generate(self, packet):

        # Validate trusted evidence packet
        if not isinstance(packet, EvidencePacket):

            raise EvidenceIntegrityError(
                "Trusted packet required."
            )

        source = packet.to_dict()

        if (
            source.get("research_only") is not True
            or source.get("source") != "verified_v3_1_report"
            or source.get("input_mode") != "manual"
        ):

            raise EvidenceIntegrityError(
                "Phase 10.9.3 requires trusted manual research evidence."
            )

        # Construct evidence-grounded prompt
        prompt, prompt_sha = build_draft_prompt(packet)

        # Generate original neural draft
        response = self.transport.generate_raw(prompt)

        status = response.status
        error = response.error_code
        parsed = None

        # Check syntax only, not semantic correctness
        if status == "completed":

            try:

                parsed = canonical_json(
                    parse_claim_draft(response.raw)
                )

            except DraftFormatError as exc:

                status = "invalid_format"
                error = str(exc)

            else:

                status = "draft_generated"

        # Preserve original generation result
        return NeuralDraft(
            packet.sha256,
            prompt_sha,
            PROMPT_VERSION,
            status,
            response.raw,
            parsed,
            error,
            response.wall_seconds,
            canonical_json(response.timing),
            canonical_json(DRAFT_OPTIONS),
            self.model_digest,
            self.server_version,
        )