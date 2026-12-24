"""Strict JSON, immutable evidence packet and stable fingerprint."""
from dataclasses import dataclass
import hashlib
import json
import math

from .config import EVIDENCE_SCHEMA_VERSION


class EvidenceIntegrityError(ValueError):
    """Do not generate an explanation when evidence cannot be verified."""


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def strict_loads(text):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("Non-finite JSON constant")

    def finite_float(token):
        number = float(token)
        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    return json.loads(text, object_pairs_hook=unique_pairs,
                      parse_constant=invalid_constant, parse_float=finite_float)


@dataclass(frozen=True)
class EvidencePacket:
    """Created only by the trusted adapter. Not an authentication mechanism."""
    _canonical: str

    @property
    def sha256(self):
        return hashlib.sha256(self._canonical.encode("utf-8")).hexdigest()

    def to_dict(self):
        return strict_loads(self._canonical)

    def llm_payload(self):
        # Strict allowlist. No patient IDs, report reasoning, hashes of model files,
        # free-text notes, labels, SQL rows or other upstream report fields.
        source = self.to_dict()
        return {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "evidence_packet_sha256": self.sha256,
            "research_only": True,
            "facts": source["facts"],
            "limitations": source["limitations"],
        }
