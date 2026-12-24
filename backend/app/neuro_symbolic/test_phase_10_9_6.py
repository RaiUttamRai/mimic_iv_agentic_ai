"""Node/route tests without external data plus actual LangGraph fixture tests."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import os
import unittest
from unittest.mock import Mock, patch

from . import config as c
from .schemas import EvidenceIntegrityError
from .evidence_retrieval import build_evidence_packet
from .neural_agent import NeuralGenerationAgent, RawResponse
from .correction_agent import BoundedCorrectionAgent
from .neuro_symbolic_graph import (WorkflowNodes, NeuroSymbolicWorkflow,
    route_upstream, route_verification, validated_request, NODE_NAMES)
from .neuro_symbolic_report import render_verified_report
from .test_phase_10_9_2 import fixture, SYNTHETIC_A
from .test_phase_10_9_4 import fixture_claims
from .test_phase_10_9_5 import response

HAS_GRAPH = (importlib.util.find_spec("langgraph") is not None and
             importlib.util.find_spec("langsmith") is not None)


class FixtureBase(unittest.TestCase):
    def setUp(self):
        self.features = dict(SYNTHETIC_A)
        self.packet = build_evidence_packet(fixture(self.features))
        self.claims = fixture_claims(self.packet)
        self.loader = Mock(return_value=self.packet)
        self.transport = Mock()
        self.transport.verify_model.return_value = {"model":c.OLLAMA_MODEL,
                                                    "digest":c.OLLAMA_MODEL_DIGEST}
        self.transport.version.return_value = "fixture"
        self.factory = Mock(side_effect=lambda: NeuralGenerationAgent(self.transport))
        self.correction_factory = Mock(side_effect=BoundedCorrectionAgent)
        self.nodes = WorkflowNodes(self.loader,self.factory,self.correction_factory)
        self.workflow = NeuroSymbolicWorkflow(self.loader,self.factory,self.correction_factory)
        for target in ("app.neuro_symbolic.neural_agent.verify_cloud_disabled_log",
                       "app.neuro_symbolic.correction_agent.verify_cloud_disabled_log"):
            p = patch(target,return_value=True)
            p.start()
            self.addCleanup(p.stop)
        env = patch.dict(os.environ,{"LANGSMITH_TRACING":"false","LANGSMITH_TRACING_V2":"false",
            "LANGCHAIN_TRACING":"false","LANGCHAIN_TRACING_V2":"false"})
        env.start()
        self.addCleanup(env.stop)

    def walk_nodes(self):
        # Explicit node/route testing, NOT a replacement for actual LangGraph.
        state = {"request":validated_request({"manual_features":self.features})}
        for name in ("evidence_retrieval","neural_generation"):
            state.update(self.nodes.guarded(name)(state))
            if route_upstream(state) == "stop":
                state.update(self.nodes.guarded("delivery_gate")(state))
                return state
        state.update(self.nodes.guarded("symbolic_verification")(state))
        if route_verification(state) == "correct":
            state.update(self.nodes.guarded("bounded_correction")(state))
        state.update(self.nodes.guarded("delivery_gate")(state))
        return state


class NodeTests(FixtureBase):
    def test_valid_initial_no_correction(self):
        self.transport.generate_raw.return_value = response(self.claims)
        state = self.walk_nodes()
        self.assertEqual(state["status"],"verified_initial")
        self.assertIn("report_canonical",state)
        self.assertNotIn("bounded_correction",state["trace"])
        self.loader.assert_called_once()
        self.transport.generate_raw.assert_called_once()
        self.correction_factory.assert_not_called()

    def test_rejected_then_corrected(self):
        self.transport.generate_raw.side_effect = [response([]),response(self.claims)]
        state = self.walk_nodes()
        self.assertEqual(state["status"],"corrected")
        self.assertEqual(state["trace"],NODE_NAMES)
        self.assertEqual(len(state["attempts"]),2)
        self.assertEqual(state["attempts"][0].draft.claims,[])
        self.assertEqual(self.transport.generate_raw.call_count,2)
        self.loader.assert_called_once()
        self.correction_factory.assert_called_once()

    def test_abstain_after_budget(self):
        self.transport.generate_raw.return_value = response([])
        state = self.walk_nodes()
        self.assertEqual(state["status"],"abstained")
        self.assertEqual(state["stop_reason"],"correction_budget_exhausted")
        self.assertNotIn("report_canonical",state)
        self.assertEqual(len(state["attempts"]),3)
        self.assertEqual(self.transport.generate_raw.call_count,3)

    def test_invalid_format_recovery(self):
        self.transport.generate_raw.side_effect = [
            RawResponse("completed",'{"claims":[{"x":1}]}',None,.1,{}),response(self.claims)]
        state = self.walk_nodes()
        self.assertEqual(state["status"],"corrected")
        self.assertEqual(state["attempts"][0].audit.to_dict()["status"],"invalid_format")
        self.assertIsNone(state["attempts"][0].audit.to_dict()["claim_violation_rate"])

    def test_transport_failure_early_stop(self):
        self.transport.generate_raw.return_value = RawResponse("generation_failed",None,"transport_error",.1,{})
        state = self.walk_nodes()
        self.assertEqual(state["status"],"abstained")
        self.assertNotIn("report_canonical",state)
        self.correction_factory.assert_not_called()
        self.transport.generate_raw.assert_called_once()

    def test_evidence_failure_no_generation(self):
        self.loader.side_effect = EvidenceIntegrityError("synthetic unavailable")
        state = self.walk_nodes()
        self.assertEqual(state["status"],"abstained")
        self.assertEqual(state["trace"],("evidence_retrieval","delivery_gate"))
        self.factory.assert_not_called()

    def test_wrong_packet_no_generation(self):
        self.loader.return_value = build_evidence_packet(fixture({**self.features,"lactate_mean":None}))
        state = self.walk_nodes()
        self.assertEqual(state["status"],"abstained")
        self.factory.assert_not_called()

    def test_preflight_failure_no_generation(self):
        self.transport.verify_model.return_value = {"model":c.OLLAMA_MODEL,"digest":"wrong"}
        state = self.walk_nodes()
        self.assertEqual(state["status"],"abstained")
        self.assertNotIn("report_canonical",state)
        self.transport.generate_raw.assert_not_called()

    def test_report_tampered_attempt_rejected(self):
        self.transport.generate_raw.side_effect = [response([]),response(self.claims)]
        state = self.walk_nodes()
        first,last = state["attempts"]
        for altered in (replace(last,previous_draft_sha256="bad"),
                         replace(last,draft=replace(last.draft,prompt_sha256="0"*64)),
                         replace(last,index=7)):
            with self.subTest(altered=altered.index):
                with self.assertRaises(EvidenceIntegrityError):
                    render_verified_report(self.packet,(first,altered),"corrected")

    def test_request_boundary(self):
        bad = [None,{},{"stay_id":1},{"manual_features":self.features,"status":"corrected"},
               {"manual_features":{**self.features,"subject_id":1}},
               {"manual_features":{**self.features,"spo2_mean":101}},
               {"manual_features":{**self.features,"map_mean":True}},
               {"manual_features":{**self.features,"map_mean":float("nan")}},
               {"manual_features":dict.fromkeys(c.FEATURES)}]
        for request in bad:
            self.assertEqual(self.workflow.invoke(request).status,"rejected_input")
        self.loader.assert_not_called()
        self.factory.assert_not_called()

    def test_tracing_boundary(self):
        with patch.dict(os.environ,{"LANGSMITH_TRACING":"true"}):
            out = self.workflow.invoke({"manual_features":self.features})
        self.assertEqual(out.stop_reason,"external_tracing_enabled")
        self.loader.assert_not_called()
        self.factory.assert_not_called()


@unittest.skipUnless(HAS_GRAPH,"LangGraph/LangSmith unavailable in this environment")
class ActualGraphTests(FixtureBase):
    def test_compile_no_side_effects(self):
        self.assertIn("bounded_correction",self.workflow.get_graph().draw_mermaid())
        self.loader.assert_not_called()
        self.factory.assert_not_called()

    def test_actual_verified_initial_and_report_detachment(self):
        self.transport.generate_raw.return_value = response(self.claims)
        result = self.workflow.invoke({"manual_features":self.features})
        self.assertEqual(result.status,"verified_initial",result.summary())
        self.assertEqual(result.trace,("evidence_retrieval","neural_generation",
                                       "symbolic_verification","delivery_gate"))
        report = result.report
        self.assertEqual(report["claims"],self.claims)
        report["claims"].clear()
        self.assertEqual(result.report["claims"],self.claims)
        self.loader.assert_called_once()
        self.transport.generate_raw.assert_called_once()

    def test_actual_correction_and_no_stale_state(self):
        self.transport.generate_raw.side_effect = [response([]),response(self.claims),
                                                    response([]),response([]),response([])]
        good = self.workflow.invoke({"manual_features":self.features})
        bad = self.workflow.invoke({"manual_features":self.features})
        self.assertEqual(good.status,"corrected",good.summary())
        self.assertEqual(bad.status,"abstained",bad.summary())
        self.assertIsNotNone(good.report)
        self.assertIsNone(bad.report)
        self.assertEqual(good.trace,NODE_NAMES)
        self.assertEqual(len(good.attempts),2)
        self.assertEqual(len(bad.attempts),3)
        self.assertEqual(self.loader.call_count,2)
        self.assertEqual(self.transport.generate_raw.call_count,5)

    def test_actual_upstream_failure_stops(self):
        self.loader.side_effect = EvidenceIntegrityError("fixture failure")
        out = self.workflow.invoke({"manual_features":self.features})
        self.assertEqual(out.status,"abstained",out.summary())
        self.assertEqual(out.trace,("evidence_retrieval","delivery_gate"))
        self.assertIsNone(out.report)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
