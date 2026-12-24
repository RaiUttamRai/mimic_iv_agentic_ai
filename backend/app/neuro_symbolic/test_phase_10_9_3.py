"""Offline tests. No actual LLM, database or fitted-model access."""
import json
import unittest
from unittest.mock import Mock, patch

from . import config as c
from .evidence_retrieval import build_evidence_packet
from .generation_schema import  parse_claim_draft
from .neural_agent import DraftTransport, NeuralGenerationAgent, RawResponse, DRAFT_OPTIONS
from .prompt_templates import build_draft_prompt, required_evidence_ids
from .schemas import EvidenceIntegrityError
from .test_phase_10_9_2 import fixture, SYNTHETIC_B


def setup_agent(response):
    transport=Mock()
    transport.verify_model.return_value={"model":c.OLLAMA_MODEL,"digest":c.OLLAMA_MODEL_DIGEST}
    transport.version.return_value="synthetic"
    transport.generate_raw.return_value=response
    with patch("app.neuro_symbolic.neural_agent.verify_cloud_disabled_log",return_value=True):
        agent=NeuralGenerationAgent(transport)
    return agent,transport


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.packet=build_evidence_packet(fixture())

    def test_coverage(self):
        self.assertEqual(len(required_evidence_ids(self.packet)),12)
        self.assertEqual(len(set(required_evidence_ids(self.packet))),12)
        with_warning=build_evidence_packet(fixture({**SYNTHETIC_B,"lactate_mean":None}))
        self.assertEqual(len(required_evidence_ids(with_warning)),13)

    def test_privacy_and_prompt(self):
        prompt,fingerprint=build_draft_prompt(self.packet)
        self.assertEqual((prompt,fingerprint),build_draft_prompt(self.packet))
        for field in ("subject_id","stay_id","mortality_target","model_sha256",self.packet.sha256):
            self.assertNotIn(field,prompt)
        self.assertIn("E001",prompt)

    def test_preserve_semantic_errors(self):
        # These claims must reach the later verifier unchanged.
        bad={"claims":[{"evidence_id":"E001","kind":"mortality_probability","value":.99},
                       {"evidence_id":"INVENTED","kind":"diagnosis","value":"unsupported"},
                       {"evidence_id":"E001","kind":"mortality_probability","value":.01}]}
        raw=json.dumps(bad)
        agent,transport=setup_agent(RawResponse("completed",raw,None,.1,{}))
        draft=agent.generate(self.packet)
        self.assertEqual(draft.status,"draft_generated")
        self.assertEqual(draft.claims,bad["claims"])
        self.assertEqual(draft.raw_response,raw)
        self.assertEqual(draft.packet_sha256,self.packet.sha256)
        self.assertFalse(draft.metadata()["verified"])
        transport.generate_raw.assert_called_once()
        changed=draft.claims
        changed[0]["value"]=0
        self.assertEqual(draft.claims[0]["value"],.99)

    def test_empty_and_missing_claims_are_preserved(self):
        parsed=parse_claim_draft('{"claims":[]}')
        self.assertEqual(parsed["claims"],[])
        # Coverage failure, not a syntactic error.
        self.assertEqual(len(parse_claim_draft('{"claims":[{"evidence_id":"E003","kind":"predicted_class","value":true}]}')["claims"]),1)

    def test_malformed_format_and_failure_retention(self):
        for raw in ("not json",'{"claims":[{"kind":"x","value":1}]}','{"claims":[],"narrative":"extra"}',
                    '{"claims":[{"evidence_id":"E001","kind":"x","value":NaN}]}'):
            agent,transport=setup_agent(RawResponse("completed",raw,None,.1,{}))
            draft=agent.generate(self.packet)
            self.assertEqual(draft.status,"invalid_format")
            self.assertEqual(draft.raw_response,raw)
            self.assertIsNone(draft.claims)
            transport.generate_raw.assert_called_once()
        agent,transport=setup_agent(RawResponse("generation_failed",'{"claims":[',"incomplete_generation",3,{}))
        draft=agent.generate(self.packet)
        self.assertEqual(draft.error_code,"incomplete_generation")
        self.assertEqual(draft.raw_response,'{"claims":[')
        self.assertIsNone(draft.claims)
        transport.generate_raw.assert_called_once()

    def test_trusted_packet_and_preflight(self):
        agent,transport=setup_agent(RawResponse("completed",'{"claims":[]}',None,.1,{}))
        with self.assertRaises(EvidenceIntegrityError):
            agent.generate({"facts":[]})
        transport.generate_raw.assert_not_called()
        transport.verify_model.return_value={"model":c.OLLAMA_MODEL,"digest":"mismatch"}
        with patch("app.neuro_symbolic.neural_agent.verify_cloud_disabled_log",return_value=True):
            with self.assertRaises(RuntimeError):
                NeuralGenerationAgent(transport)

    def test_locked_raw_transport(self):
        transport=DraftTransport()
        reply={"model":c.OLLAMA_MODEL,"done":True,"done_reason":"stop","response":'{"claims":[]}',"eval_count":5}
        with patch.object(transport,"_request",return_value=reply) as request:
            response=transport.generate_raw("synthetic")
            self.assertEqual(response.status,"completed")
            path,payload=request.call_args.args
            self.assertEqual(path,"/api/generate")
            self.assertEqual(payload["options"],DRAFT_OPTIONS)
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["format"],"json")
            self.assertNotIn("tools",payload)

    def test_truncation_preserved(self):
        transport=DraftTransport()
        reply={"model":c.OLLAMA_MODEL,"done":True,"done_reason":"length","response":'{"claims":[','eval_count':1536}
        with patch.object(transport,"_request",return_value=reply):
            response=transport.generate_raw("synthetic")
            self.assertEqual(response.error_code,"incomplete_generation")
            self.assertEqual(response.raw,'{"claims":[')


if __name__=="__main__":
    unittest.main(verbosity=2)
