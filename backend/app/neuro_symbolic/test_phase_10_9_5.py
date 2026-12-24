"""Offline scripted transport tests; no actual generation or clinical data."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from . import config as c
from .schemas import canonical_json, EvidenceIntegrityError
from .evidence_retrieval import build_evidence_packet
from .neural_agent import NeuralGenerationAgent, RawResponse
from .verification_agent import verify_draft, _verify_bound_draft
from .correction_agent import BoundedCorrectionAgent
from .correction_prompts import (build_correction_prompt, CORRECTION_PROMPT_VERSION,
                                 MAX_CORRECTIONS)
from .test_phase_10_9_2 import fixture, SYNTHETIC_A
from .test_phase_10_9_4 import make_draft, fixture_claims
from .llm_client import LocalLLMError


def response(claims):
    return RawResponse("completed", canonical_json({"claims": claims}), None, .2, {})


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.packet = build_evidence_packet(fixture())
        self.claims = fixture_claims(self.packet)
        self.transport = Mock()
        self.transport.verify_model.return_value = {"model":c.OLLAMA_MODEL,"digest":c.OLLAMA_MODEL_DIGEST}
        self.transport.version.return_value = "fixture"
        self.preflight = patch("app.neuro_symbolic.neural_agent.verify_cloud_disabled_log", return_value=True)
        self.preflight.start()
        self.addCleanup(self.preflight.stop)
        self.correction_preflight = patch("app.neuro_symbolic.correction_agent.verify_cloud_disabled_log", return_value=True)
        self.cloud = self.correction_preflight.start()
        self.addCleanup(self.correction_preflight.stop)
        self.agent = BoundedCorrectionAgent(NeuralGenerationAgent(self.transport))

    def initial(self, claims=None, raw=None, failure=None):
        return make_draft(self.packet, self.claims if claims is None else claims,
                          raw=raw, failure=failure)

    def test_already_verified_no_call(self):
        out = self.agent.correct(self.packet, self.initial())
        self.assertEqual(out.status, "verified_initial")
        self.assertEqual(out.delivered_claims, self.claims)
        self.assertEqual(len(out.attempts), 1)
        self.transport.generate_raw.assert_not_called()

    def test_missing_fields_and_coverage_fixed_by_revision(self):
        broken = deepcopy(self.claims[:7])
        del broken[0]["unit"]
        initial = self.initial(broken)
        self.transport.generate_raw.return_value = response(self.claims)
        out = self.agent.correct(self.packet, initial)
        self.assertEqual(out.status, "corrected")
        self.assertEqual(len(out.attempts), 2)
        self.assertEqual(out.attempts[0].draft, initial)
        self.assertEqual(initial.claims, broken)
        self.assertEqual(out.attempts[1].previous_draft_sha256, initial.draft_sha256)
        self.assertTrue(out.attempts[1].audit.verified)
        self.assertEqual(out.delivered_claims, self.claims)
        self.transport.generate_raw.assert_called_once()
        sent = self.transport.generate_raw.call_args.args[0]
        self.assertIn("S04:unit", sent)
        self.assertIn("missing_required_ids", sent)
        # The revision is not relabelled as an original-generation draft.
        self.assertEqual(out.attempts[1].draft.prompt_version, CORRECTION_PROMPT_VERSION)
        self.assertEqual(verify_draft(self.packet, out.attempts[1].draft).to_dict()["status"], "integrity_failed")

    def test_wrong_values_and_invented_evidence_are_not_accepted(self):
        bad = deepcopy(self.claims)
        bad[0]["value"] = .01
        bad.append({"evidence_id":"INVENTED", "kind":"diagnosis", "value":"unsupported"})
        self.transport.generate_raw.side_effect = [response(bad), response(self.claims)]
        out = self.agent.correct(self.packet, self.initial(bad))
        self.assertEqual(out.status, "corrected")
        self.assertEqual(len(out.attempts), 3)
        self.assertFalse(out.attempts[1].audit.verified)
        self.assertNotIn("INVENTED", self.transport.generate_raw.call_args.args[0])
        self.assertNotIn("diagnosis", out.delivered_claims[0]["kind"])
        self.assertEqual(self.transport.generate_raw.call_count, 2)

    def test_invalid_format_then_correct(self):
        initial = self.initial(raw='{"claims":[{"E001":{"kind":"x"}}]}')
        self.transport.generate_raw.return_value = response(self.claims)
        out = self.agent.correct(self.packet, initial)
        self.assertEqual(out.status, "corrected")
        self.assertEqual(out.attempts[0].audit.to_dict()["status"], "invalid_format")
        self.assertIsNone(out.attempts[0].audit.to_dict()["claim_violation_rate"])
        self.assertEqual(out.attempts[0].draft.raw_response, initial.raw_response)

    def test_truncated_generation_can_recover(self):
        initial = self.initial(raw='{"claims":[', failure="incomplete_generation")
        self.transport.generate_raw.return_value = response(self.claims)
        out = self.agent.correct(self.packet, initial)
        self.assertEqual(out.status, "corrected")
        self.assertEqual(out.attempts[0].draft.error_code, "incomplete_generation")

    def test_bounded_abstention(self):
        invalid = response([])
        self.transport.generate_raw.return_value = invalid
        out = self.agent.correct(self.packet, self.initial([]))
        self.assertEqual(out.status, "abstained")
        self.assertEqual(out.stop_reason, "correction_budget_exhausted")
        self.assertEqual(self.transport.generate_raw.call_count, MAX_CORRECTIONS)
        self.assertEqual(len(out.attempts), 1+MAX_CORRECTIONS)
        self.assertIsNone(out.delivered_claims)
        self.assertFalse(out.summary()["delivered"])

    def test_transport_failure_not_retried(self):
        for failure in ("transport_error", "responding_model_mismatch", "missing_response"):
            out = self.agent.correct(self.packet, self.initial(failure=failure))
            self.assertEqual(out.status,"abstained")
            self.assertEqual(len(out.attempts),1)
        self.transport.generate_raw.assert_not_called()

    def test_revision_transport_failure_stops(self):
        self.transport.generate_raw.return_value = RawResponse("generation_failed",None,"transport_error",.2,{})
        out = self.agent.correct(self.packet,self.initial([]))
        self.assertEqual(out.status,"abstained")
        self.assertEqual(out.stop_reason,"revision_failure_not_correctable")
        self.assertEqual(len(out.attempts),2)
        self.transport.generate_raw.assert_called_once()

    def test_integrity_failure_no_repair(self):
        draft = replace(self.initial(), packet_sha256="stale")
        out = self.agent.correct(self.packet,draft)
        self.assertEqual(out.status,"abstained")
        self.assertEqual(out.attempts[0].audit.to_dict()["status"],"integrity_failed")
        self.transport.generate_raw.assert_not_called()

    def test_session_mismatch_blocks_even_verified_content(self):
        out = self.agent.correct(self.packet, replace(self.initial(), server_version="other"))
        self.assertEqual(out.status,"abstained")
        self.assertIsNone(out.delivered_claims)
        self.transport.generate_raw.assert_not_called()

    def test_cloud_or_model_change_blocks_call(self):
        self.cloud.side_effect = LocalLLMError("cloud not confirmed")
        out = self.agent.correct(self.packet,self.initial([]))
        self.assertEqual(out.stop_reason,"local_preflight_failed")
        self.cloud.side_effect = None
        self.transport.verify_model.return_value = {"model":c.OLLAMA_MODEL,"digest":"changed"}
        out = self.agent.correct(self.packet,self.initial([]))
        self.assertEqual(out.stop_reason,"local_preflight_failed")
        self.transport.generate_raw.assert_not_called()

    def test_feedback_privacy_and_stable_binding(self):
        # Arbitrary injected untrusted text must not enter the next prompt.
        bad = deepcopy(self.claims)
        bad.append({"evidence_id":"PRIVATE_SENTINEL","kind":"diagnosis","value":"RAW_SENTINEL"})
        initial = self.initial(bad)
        audit = verify_draft(self.packet,initial)
        prompt, digest = build_correction_prompt(self.packet,audit,1)
        self.assertEqual((prompt,digest),build_correction_prompt(self.packet,audit,1))
        for hidden in ("PRIVATE_SENTINEL","RAW_SENTINEL","subject_id","stay_id",
                       self.packet.sha256,initial.draft_sha256,"model_sha256"):
            self.assertNotIn(hidden,prompt)
        other = build_evidence_packet(fixture({**SYNTHETIC_A,"lactate_mean":None}))
        with self.assertRaises(EvidenceIntegrityError):
            build_correction_prompt(other,audit,1)
        with self.assertRaises(ValueError):
            build_correction_prompt(self.packet,audit,MAX_CORRECTIONS+1)
        self.transport.generate_raw.return_value = response(self.claims)
        out = self.agent.correct(self.packet,initial)
        revision = out.attempts[-1].draft
        self.assertEqual(revision.prompt_sha256,digest)
        self.assertFalse(_verify_bound_draft(self.packet,revision,
                        correction_prompt_sha="0"*64,
                        correction_prompt_version=CORRECTION_PROMPT_VERSION).verified)

    def test_missing_value_must_remain_null(self):
        self.packet = build_evidence_packet(fixture({**SYNTHETIC_A,"lactate_mean":None}))
        self.claims = fixture_claims(self.packet)
        bad = deepcopy(self.claims)
        next(claim for claim in bad if claim.get("feature")=="lactate_mean"
             and claim["kind"]=="feature_measurement")["value"]=0
        self.transport.generate_raw.side_effect = [response(bad), response(self.claims)]
        out = self.agent.correct(self.packet,self.initial(bad))
        self.assertEqual(out.status,"corrected")
        self.assertFalse(out.attempts[1].audit.verified)
        self.assertIsNone(next(claim for claim in out.delivered_claims
                              if claim.get("feature")=="lactate_mean"
                              and claim["kind"]=="feature_measurement")["value"])
        # Returned claims are detached.
        changed=out.delivered_claims
        changed[0]["value"]=999
        self.assertEqual(out.delivered_claims,self.claims)


if __name__ == "__main__":
    unittest.main(verbosity=2)
