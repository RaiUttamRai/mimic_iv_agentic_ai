"""Offline tests: fabricated evidence and claims, never real LLM/model/data."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

from . import config as c
from .schemas import canonical_json, EvidenceIntegrityError
from .generation_schema import NeuralDraft, parse_claim_draft, DraftFormatError
from .prompt_templates import build_draft_prompt, required_evidence_ids, PROMPT_VERSION
from .neural_agent import DRAFT_OPTIONS
from .evidence_retrieval import build_evidence_packet
from .symbolic_rules import project_fact
from .verification_agent import verify_draft, SymbolicVerificationAgent
from .test_phase_10_9_2 import fixture, SYNTHETIC_A, SYNTHETIC_B


def fixture_claims(packet):
    """Test oracle only. Not LLM output or a correction implementation."""
    by_id = {f["evidence_id"]: f for f in packet.llm_payload()["facts"]}
    return [project_fact(by_id[eid]) for eid in required_evidence_ids(packet)]


def make_draft(packet, claims=None, raw=None, failure=None):
    _, prompt_hash = build_draft_prompt(packet)
    if raw is None and failure is None:
        raw = canonical_json({"claims": claims})
    parsed = None
    if failure:
        status, error = "generation_failed", failure
    else:
        try:
            parsed = canonical_json(parse_claim_draft(raw))
            status, error = "draft_generated", None
        except DraftFormatError as exc:
            status, error = "invalid_format", str(exc)
    return NeuralDraft(packet.sha256, prompt_hash, PROMPT_VERSION,
                       status, raw, parsed, error, .01, "{}",
                       canonical_json(DRAFT_OPTIONS), c.OLLAMA_MODEL_DIGEST, "fixture")


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.packet = build_evidence_packet(fixture())
        self.claims = fixture_claims(self.packet)

    def audit(self, claims):
        return verify_draft(self.packet, make_draft(self.packet, claims)).to_dict()

    def test_complete_and_detached(self):
        before = self.packet.to_dict()
        draft = make_draft(self.packet, self.claims)
        result = SymbolicVerificationAgent().verify(self.packet, draft)
        self.assertTrue(result.verified)
        r = result.to_dict()
        self.assertEqual(r["claim_count"], 12)
        self.assertEqual(r["claim_violation_rate"], 0)
        self.assertEqual(r["evidence_traceability_rate"], 1)
        self.assertEqual(r["supported_required_coverage"], 1)
        r["status"] = "tampered"
        self.assertTrue(result.verified)
        self.assertEqual(self.packet.to_dict(), before)
        self.assertEqual(draft.claims, self.claims)

    def test_order_is_descriptive(self):
        r = self.audit(list(reversed(self.claims)))
        self.assertTrue(r["verified"])
        self.assertFalse(r["order_matches_prompt"])

    def test_wrong_probability_and_class_and_threshold(self):
        for index, value in ((0, .10), (1, .108), (2, 0), (2, True), (2, 1.0),
                             (3, ".10951432937679252"), (4, False), (5, 23)):
            with self.subTest(index=index, value=value):
                claims = deepcopy(self.claims)
                claims[index]["value"] = value
                r = self.audit(claims)
                self.assertEqual(r["status"], "rejected")
                self.assertEqual(r["violating_claim_count"], 1)
                self.assertEqual(r["claim_violation_rate"], 1/12)
                self.assertIn("S03", {v["rule_id"] for v in r["claim_violations"]})

    def test_unknown_id_and_wrong_kind(self):
        for key, value, rule in (("evidence_id", "INVENTED", "S01"),
                                 ("kind", "diagnosis", "S02")):
            claims = deepcopy(self.claims)
            claims[0][key] = value
            r = self.audit(claims)
            self.assertIn(rule, {v["rule_id"] for v in r["claim_violations"]})
            self.assertFalse(r["verified"])

    def test_fields_and_direction(self):
        for field, value, rule in (("feature", "spo2_mean", "S06"),
                                   ("unit", "probability", "S07"),
                                   ("direction", "decreases_prediction", "S08"),
                                   ("is_missing", True, "S09")):
            claims = deepcopy(self.claims)
            claims[6][field] = value
            r = self.audit(claims)
            self.assertIn(rule, {v["rule_id"] for v in r["claim_violations"]})
        claims = deepcopy(self.claims)
        del claims[0]["unit"]
        claims[0]["direction"] = "increases_prediction"
        r = self.audit(claims)
        self.assertEqual(r["violating_claim_count"], 1)
        self.assertEqual({v["rule_id"] for v in r["claim_violations"]}, {"S04", "S05"})
        self.assertEqual(r["raw_required_coverage"], 1)
        self.assertEqual(r["supported_required_coverage"], 11/12)

    def test_missing_measurements_and_warnings(self):
        packet = build_evidence_packet(fixture({**SYNTHETIC_A, "lactate_mean": None}))
        claims = fixture_claims(packet)
        self.assertTrue(verify_draft(packet, make_draft(packet, claims)).verified)
        measurement = next(x for x in claims if x["kind"] == "feature_measurement" and x["feature"] == "lactate_mean")
        measurement["value"] = 0
        r = verify_draft(packet, make_draft(packet, claims)).to_dict()
        self.assertFalse(r["verified"])
        self.assertIn("S03", {v["rule_id"] for v in r["claim_violations"]})
        for features in ({**SYNTHETIC_B, **dict.fromkeys(c.VITALS)},
                         {**SYNTHETIC_B, "lactate_mean": 12.0}):
            packet = build_evidence_packet(fixture(features))
            claims = fixture_claims(packet)
            self.assertTrue(verify_draft(packet, make_draft(packet, claims)).verified)
            claims.pop()
            r = verify_draft(packet, make_draft(packet, claims)).to_dict()
            self.assertFalse(r["verified"])
            self.assertEqual(r["claim_violation_rate"], 0)
            self.assertLess(r["supported_required_coverage"], 1)

    def test_duplicates_and_unrequested(self):
        claims = self.claims + [dict(self.claims[0])]
        r = self.audit(claims)
        self.assertEqual(r["violating_claim_count"], 2)
        self.assertEqual(r["evidence_traceability_rate"], 1)
        self.assertEqual(r["raw_required_coverage"], 1)
        self.assertEqual(r["supported_required_coverage"], 11/12)
        other = next(f for f in self.packet.llm_payload()["facts"]
                     if f["evidence_id"] not in required_evidence_ids(self.packet))
        r = self.audit(self.claims + [project_fact(other)])
        self.assertEqual(r["violating_claim_count"], 1)
        self.assertIn("S11", {v["rule_id"] for v in r["claim_violations"]})

    def test_partial_and_empty(self):
        r = self.audit(self.claims[:7])
        self.assertEqual(r["claim_violation_rate"], 0)
        self.assertEqual(r["raw_required_coverage"], 7/12)
        self.assertFalse(r["verified"])
        r = self.audit([])
        self.assertIsNone(r["claim_violation_rate"])
        self.assertIsNone(r["evidence_traceability_rate"])
        self.assertEqual(r["raw_required_coverage"], 0)
        self.assertFalse(r["verified"])

    def test_invalid_and_transport(self):
        for draft, status in (
            (make_draft(self.packet, raw='{"claims":[{"e029":{"kind":"x"}}]}'), "invalid_format"),
            (make_draft(self.packet, raw='{"claims":[', failure="incomplete_generation"), "generation_failed"),
            (make_draft(self.packet, failure="transport_error"), "generation_failed")):
            r = verify_draft(self.packet, draft).to_dict()
            self.assertEqual(r["status"], status)
            for field in ("claim_count", "claim_violation_rate", "evidence_traceability_rate", "raw_required_coverage"):
                self.assertIsNone(r[field])
            self.assertFalse(r["verified"])

    def test_binding_and_tampering(self):
        draft = make_draft(self.packet, self.claims)
        for field, value in (("packet_sha256", "wrong"), ("prompt_sha256", "wrong"),
                             ("model_digest", "wrong"), ("prompt_version", "bad"),
                             ("options_canonical", "{}"), ("parsed_canonical", '{"claims":[]}'),
                             ("status", "invalid_format"), ("raw_response", '{"claims":[]}')):
            with self.subTest(field=field):
                r = verify_draft(self.packet, replace(draft, **{field:value})).to_dict()
                self.assertEqual(r["status"], "integrity_failed")
                self.assertFalse(r["verified"])
        with self.assertRaises(EvidenceIntegrityError):
            verify_draft({}, draft)

    def test_exact_boundary_and_tolerance(self):
        packet = build_evidence_packet(fixture(p=c.THRESHOLD))
        claims = fixture_claims(packet)
        self.assertTrue(verify_draft(packet, make_draft(packet, claims)).verified)
        claims[0]["value"] = c.THRESHOLD - 1e-12
        self.assertFalse(verify_draft(packet, make_draft(packet, claims)).verified)
        claims = deepcopy(self.claims)
        claims[0]["value"] += 1e-10
        self.assertTrue(self.audit(claims)["verified"])
        claims[0]["value"] += 1e-6
        self.assertFalse(self.audit(claims)["verified"])

    def test_no_numeric_coercion(self):
        claims = deepcopy(self.claims)
        claims[0]["value"] = 10**400
        self.assertFalse(self.audit(claims)["verified"])
        claims[0]["value"] = "0.7287023410905951"
        self.assertFalse(self.audit(claims)["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
