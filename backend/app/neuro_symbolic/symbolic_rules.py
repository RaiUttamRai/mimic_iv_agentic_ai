"""Versioned deterministic constraints for the structured claim language.

Evidence agreement, not clinical truth. No medical inference or LLM calls.
"""
import math

RULESET_VERSION = "ns-rules-1.0.0-dev"
CLAIM_FIELDS = ("evidence_id", "kind", "value", "feature", "unit",
                "direction", "is_missing")
PROBABILITY_TOLERANCE = 1e-8
MEASUREMENT_TOLERANCE = 1e-6
SHAP_PP_TOLERANCE = 1e-6

# Protocol constraints (S10/S11) are not evidence contradictions.
RULES = {
    "S01": "unknown_evidence_id",
    "S02": "kind_mismatch",
    "S03": "value_mismatch",
    "S04": "missing_field",
    "S05": "unexpected_field",
    "S06": "feature_mismatch",
    "S07": "unit_mismatch",
    "S08": "direction_mismatch",
    "S09": "missing_flag_mismatch",
    "S10": "duplicate_evidence_id",
    "S11": "unrequested_evidence_id",
    "R01": "integrity_failure",
    "R02": "invalid_format",
    "R03": "incomplete_required_coverage",
    "R04": "generation_failure",
}

def project_fact(fact):
    """Only the fields expressible by the existing draft schema."""
    return {field: fact[field] for field in CLAIM_FIELDS if field in fact}


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _sign(value):
    return (value > 0) - (value < 0)


def value_agrees(kind, observed, expected, threshold):
    """No bool/number equivalence, no unit conversions, no relative tolerance."""
    if expected is None or isinstance(expected, str) or type(expected) is bool:
        return type(observed) is type(expected) and observed == expected
    if kind in ("predicted_class", "missing_feature_count", "observation_window"):
        return type(observed) is int and observed == expected
    if not _number(observed) or not _number(expected):
        return False
    if kind == "decision_threshold":
        return observed == expected
    if kind in ("mortality_probability", "shap_baseline"):
        if not 0 <= observed <= 1:
            return False
        if kind == "mortality_probability" and (observed >= threshold) != (expected >= threshold):
            return False
        tolerance = PROBABILITY_TOLERANCE
    elif kind == "shap_contribution":
        if _sign(observed) != _sign(expected):
            return False
        tolerance = SHAP_PP_TOLERANCE
    elif kind == "feature_measurement":
        tolerance = MEASUREMENT_TOLERANCE
    else:
        return False
    return abs(observed - expected) <= tolerance


def check_claim(claim, fact, threshold):
    """Return semantic constraint IDs and affected fields for one parsed claim."""
    if fact is None:
        return [("S01", "evidence_id")]
    expected = project_fact(fact)
    violations = []
    for field in expected:
        if field not in claim:
            violations.append(("S04", field))
    for field in claim:
        if field not in expected:
            violations.append(("S05", field))
    for field, rule in (("kind", "S02"), ("feature", "S06"), ("unit", "S07"),
                        ("direction", "S08"), ("is_missing", "S09")):
        if field in expected and field in claim:
            if type(claim[field]) is not type(expected[field]) or claim[field] != expected[field]:
                violations.append((rule, field))
    if not value_agrees(expected["kind"], claim["value"], expected["value"], threshold):
        violations.append(("S03", "value"))
    return violations
