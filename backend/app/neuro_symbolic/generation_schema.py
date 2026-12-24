"""Syntactic claim contract. Deliberately does NOT decide factual validity."""
from dataclasses import dataclass
import hashlib
import math

from .schemas import canonical_json, strict_loads

GENERATION_SCHEMA_VERSION = "1.0.0"
MAX_CLAIMS = 32
MAX_STRING = 256


class DraftFormatError(ValueError):
    """A structural failure. Keep the original response for analysis."""


def _string(value):
    return isinstance(value, str) and 0 < len(value) <= MAX_STRING


def parse_claim_draft(raw):
    """Return exact parsed claims, including incorrect values/IDs/duplicates.

    No repair, filling defaults, coercion, filtering, ranking, or semantic checks.
    Unknown kinds/IDs and unsupported statements in scalar fields are retained for
    the upcoming symbolic audit. Extra fields or narrative prevent typed parsing.
    """
    try:
        obj = strict_loads(raw)
    except (TypeError, ValueError) as exc:
        raise DraftFormatError("not_strict_json") from None
    if not isinstance(obj, dict) or set(obj) != {"claims"}:
        raise DraftFormatError("wrong_report_structure")
    claims = obj["claims"]
    if not isinstance(claims, list) or len(claims) > MAX_CLAIMS:
        raise DraftFormatError("invalid_claim_list")
    required = {"evidence_id", "kind", "value"}
    optional = {"feature", "unit", "direction", "is_missing"}
    for claim in claims:
        if not isinstance(claim, dict) or not required <= set(claim) <= required | optional:
            raise DraftFormatError("invalid_claim_fields")
        if not _string(claim["evidence_id"]) or not _string(claim["kind"]):
            raise DraftFormatError("invalid_claim_id_or_kind")
        value = claim["value"]
        if value is not None and type(value) not in (str, int, float, bool):
            raise DraftFormatError("non_scalar_claim_value")
        if isinstance(value, str) and len(value) > MAX_STRING:
            raise DraftFormatError("claim_value_too_long")
        if type(value) is float and not math.isfinite(value):
            raise DraftFormatError("nonfinite_claim_value")
        for key in ("feature", "unit", "direction"):
            if key in claim and claim[key] is not None and not _string(claim[key]):
                raise DraftFormatError("invalid_claim_text_field")
        if "is_missing" in claim and claim["is_missing"] is not None and type(claim["is_missing"]) is not bool:
            raise DraftFormatError("invalid_missing_flag_type")
    return obj


@dataclass(frozen=True)
class NeuralDraft:
    """Immutable first attempt, bound to the original evidence packet locally."""
    packet_sha256: str
    prompt_sha256: str
    prompt_version: str
    status: str
    raw_response: str | None
    parsed_canonical: str | None
    error_code: str | None
    wall_seconds: float
    timing_canonical: str
    options_canonical: str
    model_digest: str
    server_version: str

    @property
    def draft_sha256(self):
        # No time-dependent telemetry in draft content identity.
        return hashlib.sha256(canonical_json({
            "packet_sha256": self.packet_sha256, "prompt_sha256": self.prompt_sha256,
            "model_digest": self.model_digest, "options": strict_loads(self.options_canonical),
            "status": self.status, "raw_response": self.raw_response,
            "error_code": self.error_code,
        }).encode("utf-8")).hexdigest()

    @property
    def claims(self):
        if self.parsed_canonical is None:
            return None
        return strict_loads(self.parsed_canonical)["claims"]

    @property
    def timing(self):
        return strict_loads(self.timing_canonical)

    def metadata(self):
        """No claim values or patient-level content printed by default."""
        return {"packet_sha256": self.packet_sha256, "draft_sha256": self.draft_sha256,
                "prompt_sha256": self.prompt_sha256, "prompt_version": self.prompt_version,
                "status": self.status, "error_code": self.error_code,
                "claim_count": None if self.claims is None else len(self.claims),
                "wall_seconds": self.wall_seconds, "timing": self.timing,
                "options": strict_loads(self.options_canonical),
                "model_digest": self.model_digest, "server_version": self.server_version,
                "research_only": True, "verified": False}
