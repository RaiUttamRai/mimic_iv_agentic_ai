"""Phase 10.9.6: separate, manual-only neuro-symbolic research LangGraph.

The upstream eight-agent graph remains unchanged. Only in-process trusted
test factories can be injected. No automatic retries/checkpointer/logging,
database access or patient-level persistence.
"""
from dataclasses import dataclass, field
import math
import os
from threading import Lock
import time

from . import config as c
from .schemas import EvidencePacket, EvidenceIntegrityError, strict_loads
from .generation_schema import NeuralDraft
from .evidence_retrieval import retrieve_manual_evidence
from .prompt_templates import required_evidence_ids
from .neural_agent import NeuralGenerationAgent
from .verification_agent import verify_draft
from .correction_agent import BoundedCorrectionAgent, CorrectionAttempt, _eligible
from .neuro_symbolic_report import render_verified_report
from .neuro_symbolic_state import NeuroSymbolicState, NeuroSymbolicInput, NeuroSymbolicOutput

NODE_NAMES = ("evidence_retrieval", "neural_generation", "symbolic_verification",
              "bounded_correction", "delivery_gate")
DELIVERABLE = ("verified_initial", "corrected")
TERMINAL = (*DELIVERABLE, "abstained", "rejected_input", "failed")


@dataclass(frozen=True)
class NeuroSymbolicResult:
    status: str
    stop_reason: str
    trace: tuple[str, ...] = ()
    stage_seconds: tuple[tuple[str, float], ...] = ()
    workflow_wall_seconds: float = 0.0
    # Private in-process research artifacts. Never expose through API/logs.
    packet: EvidencePacket | None = field(default=None, repr=False)
    initial_draft: NeuralDraft | None = field(default=None, repr=False)
    attempts: tuple[CorrectionAttempt, ...] = field(default=(), repr=False)
    _report_canonical: str | None = field(default=None, repr=False)

    @property
    def report(self):
        if self.status not in DELIVERABLE or self._report_canonical is None:
            return None
        return strict_loads(self._report_canonical)

    def summary(self):
        """Sanitized internal single-case metadata; aggregate before disclosure."""
        return {
            "status": self.status, "stop_reason": self.stop_reason,
            "research_only": True, "trace": list(self.trace),
            "stage_seconds": dict(self.stage_seconds),
            "workflow_wall_seconds": self.workflow_wall_seconds,
            "initial_generated": self.initial_draft is not None,
            "initial_verified": self.attempts[0].audit.verified if self.attempts else None,
            "correction_attempts": max(0,len(self.attempts)-1),
            "delivered": self.report is not None,
            "attempts": [row.summary() for row in self.attempts],
        }


def tracing_disabled():
    for name in ("LANGSMITH_TRACING","LANGSMITH_TRACING_V2",
                 "LANGCHAIN_TRACING_V2","LANGCHAIN_TRACING"):
        if os.environ.get(name,"").strip().lower() not in ("","0","false","no","off"):
            return False
    return True


def validated_request(request):
    """Only 11 flat manual numerical/null fields; no IDs or internal state."""
    if type(request) is not dict or set(request) != {"manual_features"}:
        raise ValueError("Only manual_features is accepted.")
    features = request["manual_features"]
    if type(features) is not dict or set(features) != set(c.FEATURES):
        raise ValueError("Wrong manual feature schema.")
    result = {}
    for k in c.FEATURES:
        v = features[k]
        if v is not None:
            if type(v) not in (int,float) or not 0 <= v <= 1e12 or not math.isfinite(v):
                raise ValueError("Invalid manual measurement.")
        result[k] = v
    if all(v is None for v in result.values()):
        raise ValueError("All inputs are missing.")
    if result["spo2_mean"] is not None and result["spo2_mean"] > 100:
        raise ValueError("Invalid SpO2.")
    hr = [result[k] for k in ("heart_rate_min","heart_rate_mean","heart_rate_max")
          if result[k] is not None]
    if hr != sorted(hr):
        raise ValueError("Inconsistent heart-rate ordering.")
    return {"manual_features": result}


def _bind_packet(packet, features):
    """Check trusted evidence identity and exact measurement/request parity."""
    if not isinstance(packet,EvidencePacket):
        raise EvidenceIntegrityError("No trusted evidence packet.")
    source = packet.to_dict()
    if (source.get("source") != "verified_v3_1_report"
        or source.get("input_mode") != "manual"
        or source.get("research_only") is not True
        or source.get("schema_version") != c.EVIDENCE_SCHEMA_VERSION
        or source["provenance"]["model"] != dict(c.MODEL_IDENTITY)
        or source["provenance"]["reference"] != dict(c.REFERENCE_IDENTITY)):
        raise EvidenceIntegrityError("Evidence provenance mismatch.")
    required_evidence_ids(packet)
    facts = source["facts"]
    if len({f["evidence_id"] for f in facts}) != len(facts):
        raise EvidenceIntegrityError("Duplicate packet IDs.")
    observed = {f["feature"]:f["value"] for f in facts if f["kind"]=="feature_measurement"}
    if observed != features:
        raise EvidenceIntegrityError("Evidence/request mismatch.")


class WorkflowNodes:
    """Trusted node implementations, independently testable without LangGraph."""
    def __init__(self, evidence_loader, neural_factory, correction_factory):
        self.evidence_loader = evidence_loader
        self.neural_factory = neural_factory
        self.correction_factory = correction_factory

    def evidence_retrieval(self,state):
        features = state["request"]["manual_features"]
        packet = self.evidence_loader(dict(features))
        _bind_packet(packet,features)
        return {"packet":packet}

    def neural_generation(self,state):
        # Constructor verifies local-only startup marker, model/digest and server.
        session = self.neural_factory()
        if not isinstance(session, NeuralGenerationAgent):
            raise TypeError("Trusted local generation agent required.")
        draft = session.generate(state["packet"])
        if not isinstance(draft,NeuralDraft):
            raise TypeError("No neural draft.")
        return {"session":session,"initial_draft":draft}

    def symbolic_verification(self,state):
        draft, packet, session = state["initial_draft"],state["packet"],state["session"]
        audit = verify_draft(packet,draft)
        row = CorrectionAttempt(0,None,draft,audit)
        if (draft.model_digest != session.model_digest
            or draft.server_version != session.server_version):
            return {"attempts":(row,), "status":"abstained","stop_reason":"session_mismatch"}
        if audit.verified:
            return {"attempts":(row,), "status":"verified_initial","stop_reason":"initial_passed"}
        if not _eligible(draft,audit):
            return {"attempts":(row,), "status":"abstained","stop_reason":"initial_failure_not_correctable"}
        return {"attempts":(row,), "status":"needs_correction","stop_reason":"initial_not_verified"}

    def bounded_correction(self,state):
        # Existing agent rechecks initial draft; no duplicate RF/SHAP/LLM call.
        packet, initial = state["packet"],state["initial_draft"]
        agent = self.correction_factory(state["session"])
        outcome = agent.correct(packet,initial)
        if (not outcome.attempts or outcome.attempts[0].draft != initial
            or outcome.status not in ("corrected","abstained")):
            raise EvidenceIntegrityError("Correction result inconsistent.")
        # Verify the existing first audit and recheck match, ignoring timing.
        a = state["attempts"][0].audit.to_dict()
        b = outcome.attempts[0].audit.to_dict()
        a.pop("verifier_wall_seconds",None)
        b.pop("verifier_wall_seconds",None)
        if a != b:
            raise EvidenceIntegrityError("Initial audit changed during correction.")
        return {"attempts":outcome.attempts,"status":outcome.status,
                "stop_reason":outcome.stop_reason}

    def delivery_gate(self,state):
        status = state.get("status")
        if status not in DELIVERABLE:
            if status not in TERMINAL:
                return {"status":"failed","stop_reason":"no_terminal_decision"}
            return {}
        report = render_verified_report(state["packet"],state["attempts"],status)
        return {"report_canonical":report}

    def guarded(self,name):
        function = getattr(self,name)
        def node(state):
            start = time.perf_counter()
            trace = (*state.get("trace",()),name)
            timings = dict(state.get("stage_seconds",{}))
            try:
                update = function(state)
            except Exception:
                # No exception text, stack trace, feature values or raw draft
                # in this returned failure. Earlier completed state retained.
                update = {"status":"abstained" if name != "delivery_gate" else "failed",
                          "stop_reason":name+"_failed"}
            timings[name] = time.perf_counter()-start
            return {**update,"trace":trace,"stage_seconds":timings}
        return node


def route_upstream(state):
    return "stop" if state.get("status") in TERMINAL else "continue"


def route_verification(state):
    return "correct" if state.get("status") == "needs_correction" else "finish"


def _compile(nodes):
    from langgraph.graph import StateGraph,START,END
    builder = StateGraph(NeuroSymbolicState,input_schema=NeuroSymbolicInput,
                         output_schema=NeuroSymbolicOutput)
    for name in NODE_NAMES:
        builder.add_node(name,nodes.guarded(name))
    builder.add_edge(START,"evidence_retrieval")
    builder.add_conditional_edges("evidence_retrieval",route_upstream,
        {"continue":"neural_generation","stop":"delivery_gate"})
    builder.add_conditional_edges("neural_generation",route_upstream,
        {"continue":"symbolic_verification","stop":"delivery_gate"})
    builder.add_conditional_edges("symbolic_verification",route_verification,
        {"correct":"bounded_correction","finish":"delivery_gate"})
    builder.add_edge("bounded_correction","delivery_gate")
    builder.add_edge("delivery_gate",END)
    return builder.compile()


class NeuroSymbolicWorkflow:
    def __init__(self,evidence_loader=retrieve_manual_evidence,
                 neural_factory=NeuralGenerationAgent,
                 correction_factory=BoundedCorrectionAgent):
        self._nodes = WorkflowNodes(evidence_loader,neural_factory,correction_factory)
        self._compiled = None
        self._lock = Lock()

    def _get_compiled(self):
        with self._lock:
            if self._compiled is None:
                self._compiled = _compile(self._nodes)
            return self._compiled

    def get_graph(self):
        """Compilation/visualization only; no prediction or LLM calls."""
        return self._get_compiled().get_graph()

    def invoke(self,request):
        start = time.perf_counter()
        try:
            request = validated_request(request)
        except (TypeError,ValueError,OverflowError):
            return NeuroSymbolicResult("rejected_input","invalid_manual_request",
                                        workflow_wall_seconds=time.perf_counter()-start)
        if not tracing_disabled():
            return NeuroSymbolicResult("failed","external_tracing_enabled",
                                        workflow_wall_seconds=time.perf_counter()-start)
        try:
            from langsmith import tracing_context
            with tracing_context(enabled=False):
                state = self._get_compiled().invoke({"request":request})
        except Exception:
            return NeuroSymbolicResult("failed","graph_execution_failed",
                                        workflow_wall_seconds=time.perf_counter()-start)
        status = state.get("status")
        report = state.get("report_canonical")
        reason = state.get("stop_reason","missing_stop_reason")
        if status not in TERMINAL or (status in DELIVERABLE) != (report is not None):
            status,reason,report = "failed","inconsistent_terminal_state",None
        return NeuroSymbolicResult(status,reason,tuple(state.get("trace",())),
            tuple(state.get("stage_seconds",{}).items()),time.perf_counter()-start,
            state.get("packet"),state.get("initial_draft"),tuple(state.get("attempts",())),report)


neuro_symbolic_graph = NeuroSymbolicWorkflow()


if __name__ == "__main__":
    print("PHASE 10.9.6 — NEURO-SYMBOLIC LANGGRAPH")
    print(neuro_symbolic_graph.get_graph().draw_mermaid())
    print("Graph compiled. No inference, database access or LLM generation performed.")
    print("Research use only.")
