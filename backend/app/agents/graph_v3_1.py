from collections.abc import Mapping
from copy import deepcopy
import json
import os
from threading import Lock

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.agents import reasoning_agent_v3_1 as reasoning
from app.agents import report_agent_v3_1 as reporter
from app.agents.state_v3_1 import (
    MortalityAgentStateV31, MortalityGraphInputV31, MortalityGraphOutputV31,
)

FEATURE_TABLE = "ml.mortality_features_v3_clean"
REQUEST_KEYS = {"input_mode", "stay_id", "manual_features"}
DB_COLUMNS = ("stay_id", "subject_id", *engine.FEATURE_COLUMNS)
DB_SQL = f"SELECT {', '.join(DB_COLUMNS)} FROM {FEATURE_TABLE} WHERE stay_id = :stay_id LIMIT 2"

AGENT_NAMES = (
    "supervisor_agent", "data_agent", "manual_input_agent", "data_quality_agent",
    "ml_agent", "explainability_agent", "reasoning_agent", "report_agent",
)
NEXT_AGENT = {
    "data_agent": "data_quality_agent",
    "manual_input_agent": "data_quality_agent",
    "data_quality_agent": "ml_agent",
    "ml_agent": "explainability_agent",
    "explainability_agent": "reasoning_agent",
    "reasoning_agent": "report_agent",
}


class DataLookupIntegrityError(RuntimeError):
    """Unexpected database schema, duplicate stay, or wrong row linkage."""


def _valid_id(value):
    return type(value) is int and 0 < value <= 2**63-1


def load_stay_features_v3_1(stay_id):
    """Trusted server-side database adapter; read only, never select target.

    Called only in database mode; imports DB dependencies lazily so manual
    mode does not need a running database. Returns a projected row or None.
    """
    if not _valid_id(stay_id):
        raise ValueError("Invalid stay identifier.")
    from sqlalchemy import text
    from app.database import engine as db_engine

    with db_engine.connect() as connection:
        # PostgreSQL: enforce read-only transaction at the database boundary.
        connection.execute(text("SET TRANSACTION READ ONLY"))
        rows = connection.execute(text(DB_SQL), {"stay_id":stay_id}).mappings().all()
    if len(rows) > 1:
        raise DataLookupIntegrityError("Duplicate ICU stay in feature source.")
    return dict(rows[0]) if rows else None


def _error(status, code, message, **extra):
    return {
        "workflow_status": status, "error_code": code, "error": message,
        **extra,
    }


def supervisor_agent_v3_1(state):
    request = state["request"]
    if not isinstance(request, dict) or set(request) - REQUEST_KEYS:
        return _error("rejected","invalid_request","Only input_mode, stay_id or manual_features are accepted.")
    stay_id = request.get("stay_id")
    manual = request.get("manual_features")
    mode = request.get("input_mode")
    if stay_id is None and manual is None:
        return _error("rejected","empty_request","Provide either stay_id or manual_features.")
    if stay_id is not None and manual is not None:
        return _error("rejected","conflicting_inputs","Provide only one input mode.")
    inferred = "database" if stay_id is not None else "manual"
    if mode is not None and mode != inferred:
        return _error("rejected","mode_mismatch","Input mode does not match supplied input.")
    if inferred == "database":
        if not _valid_id(stay_id):
            return _error("rejected","invalid_stay_id","stay_id must be a positive integer.")
        return {"input_mode":"database","stay_id":stay_id,
                "supervisor_decision":"data_agent"}
    if not isinstance(manual, dict):
        return _error("rejected","invalid_manual_input","manual_features must be a dictionary.")
    return {"input_mode":"manual","stay_id":None,"subject_id":None,
            "supervisor_decision":"manual_input_agent"}


def data_agent_v3_1(state, database_loader):
    requested_id = state["stay_id"]
    try:
        row = database_loader(requested_id)
    except DataLookupIntegrityError:
        return _error("failed","database_integrity_error","Database feature source failed row integrity validation.")
    except Exception:
        # Do not leak query/connection details or patient data in public errors.
        return _error("failed","database_lookup_failed","Database feature lookup failed.")
    if row is None:
        return _error("rejected","stay_not_found","Requested ICU stay was not found.")
    if not isinstance(row, Mapping) or set(row) != set(DB_COLUMNS):
        return _error("failed","database_schema_error","Unexpected database feature column schema.")
    if not _valid_id(row["stay_id"]) or row["stay_id"] != requested_id or not _valid_id(row["subject_id"]):
        return _error("failed","database_linkage_error","Database row identifiers do not match requested stay.")
    return {"subject_id":row["subject_id"],
            "raw_features":{k:row[k] for k in engine.FEATURE_COLUMNS}}


def manual_input_agent_v3_1(state):
    # Do not coerce values in this branch; the strict quality guard is authoritative.
    return {"raw_features":deepcopy(state["request"]["manual_features"])}


def data_quality_agent_v3_1(state):
    try:
        normalized, report = quality._assess(state["raw_features"],state["input_mode"])
    except quality.ReferenceIntegrityError:
        return _error("failed","reference_integrity_error","Training reference could not be verified.")
    if normalized is None:
        return _error("rejected","invalid_features","Input rejected by data-quality safeguards.",
                      rejection_details={"status":"rejected","errors":deepcopy(report["errors"]),
                                         "research_only":True})
    return {"features":normalized,"data_quality":report}


def ml_agent_v3_1(state):
    try:
        # Single inference call. The explainability node reuses the cached model,
        # but never calls predict() or predict_proba() again.
        prediction = engine.get_predictor().predict(state["features"])
    except engine.ModelIntegrityError:
        return _error("failed","model_integrity_error","Locked model or configuration could not be verified.")
    except engine.PredictionExecutionError:
        return _error("failed","prediction_execution_error","Locked model inference failed.")
    except engine.PredictionInputError:
        return _error("failed","normalized_feature_error","Normalized feature state failed prediction validation.")
    return {"prediction":prediction}


def explainability_agent_v3_1(state):
    q,p = state["data_quality"],state["prediction"]
    # Distinguish inconsistent prediction evidence from an unavailable explanation.
    try:
        probability, label, missing = reasoning._verify_prediction(p)
        reasoning._verify_quality(q,q["status"],missing)
    except reasoning.ReasoningIntegrityError:
        return _error("failed","prediction_evidence_error","Prediction and data-quality evidence disagree.")
    assessment = {"status":q["status"],"prediction":p,"data_quality":q,"research_only":True}
    try:
        predictor = engine.get_predictor()
        explanation = xai._explain_normalized(predictor,state["features"],p)
    except engine.ModelIntegrityError:
        return _error("failed","model_integrity_error","Locked model could not be verified for explanation.")
    except xai.ExplanationError:
        # Genuine unavailable SHAP is not a failed mortality prediction.
        # The reasoning and report agents still validate the retained evidence.
        assessment.update(explanation=None, explanation_status="failed",
                          explanation_error="TreeSHAP explanation could not be verified.")
    else:
        assessment.update(explanation=explanation,explanation_status="verified")
    return {"assessment_v3_1":assessment}


def _reasoning_node(state):
    result = reasoning.reasoning_agent_v3_1(state)
    if result.get("error"):
        return _error("failed","reasoning_integrity_error","Reasoning evidence consistency check failed.")
    return result


def _report_node(state):
    result = reporter.report_agent_v3_1(state)
    if result.get("error"):
        return _error("failed","report_integrity_error","Research report consistency check failed.")
    return {**result,"workflow_status":result["final_report"]["status"]}


def _trace_node(name, function):
    def node(state: MortalityAgentStateV31):
        trace = [*state.get("trace",[]),name]
        if state.get("error"):
            return {"trace":trace}
        try:
            update = function(state)
            if not isinstance(update,dict):
                raise TypeError("Invalid node return.")
        except Exception:
            update = _error("failed","node_execution_error",f"Unexpected failure in {name}.")
        return {**update,"trace":trace}
    return node


def make_nodes(database_loader):
    nodes = {
        "supervisor_agent":supervisor_agent_v3_1,
        "data_agent":lambda state: data_agent_v3_1(state,database_loader),
        "manual_input_agent":manual_input_agent_v3_1,
        "data_quality_agent":data_quality_agent_v3_1,
        "ml_agent":ml_agent_v3_1,
        "explainability_agent":explainability_agent_v3_1,
        "reasoning_agent":_reasoning_node,
        "report_agent":_report_node,
    }
    return {name:_trace_node(name,function) for name,function in nodes.items()}


def route_supervisor(state: MortalityAgentStateV31):
    if state.get("error"):
        return "end"
    decision = state.get("supervisor_decision")
    return decision if decision in ("data_agent","manual_input_agent") else "end"


def check_agent_status(state: MortalityAgentStateV31):
    return "end" if state.get("error") else "continue"


def _compile_graph(database_loader):
    from langgraph.graph import StateGraph, START, END

    workflow = StateGraph(MortalityAgentStateV31,
                          input_schema=MortalityGraphInputV31,
                          output_schema=MortalityGraphOutputV31)
    for name,node in make_nodes(database_loader).items():
        workflow.add_node(name,node)
    workflow.add_edge(START,"supervisor_agent")
    workflow.add_conditional_edges("supervisor_agent",route_supervisor,
        {"data_agent":"data_agent","manual_input_agent":"manual_input_agent","end":END})
    for source,target in NEXT_AGENT.items():
        workflow.add_conditional_edges(source,check_agent_status,{"continue":target,"end":END})
    workflow.add_edge("report_agent",END)
    # No checkpointer or persistent state. Each invocation is an independent request.
    return workflow.compile()


def _trace_disabled():
    # Refuse execution when common LangSmith/LangChain tracing flags are enabled.
    # This is defense-in-depth in addition to per-invocation tracing_context.
    for name in ("LANGSMITH_TRACING","LANGSMITH_TRACING_V2","LANGCHAIN_TRACING_V2","LANGCHAIN_TRACING"):
        if os.environ.get(name,"").strip().lower() not in ("","0","false","no","off"):
            return False
    return True


def _validate_output(result):
    if not isinstance(result,dict):
        return _error("failed","invalid_graph_output","Graph did not produce a structured output.",trace=[])
    status = result.get("workflow_status")
    if status in ("complete","partial"):
        report = result.get("final_report")
        if result.get("error") or not isinstance(report,dict) or report.get("status") != status or report.get("research_only") is not True:
            return _error("failed","invalid_graph_output","Graph result failed status validation.",trace=[])
    elif status in ("failed","rejected"):
        if not result.get("error") or "final_report" in result:
            return _error("failed","invalid_graph_output","Graph failure state is inconsistent.",trace=[])
    else:
        return _error("failed","invalid_graph_output","Graph did not reach a terminal status.",trace=[])
    try:
        return json.loads(json.dumps(result,allow_nan=False))
    except (ValueError,TypeError,OverflowError):
        return _error("failed","invalid_graph_output","Graph output is not strict JSON.",trace=[])


class MortalityWorkflowV31:
    """Strict public request boundary; compiled graph never accepts injected state."""
    def __init__(self,database_loader):
        self._database_loader = database_loader
        self._compiled = None
        self._lock = Lock()

    def _get_compiled(self):
        with self._lock:
            if self._compiled is None:
                self._compiled = _compile_graph(self._database_loader)
            return self._compiled

    def invoke(self,request):
        if not isinstance(request,dict):
            return _error("rejected","invalid_request","Request must be a dictionary.",trace=[])
        if set(request)-REQUEST_KEYS:
            return _error("rejected","invalid_request","Unknown request fields; internal state injection is not allowed.",trace=[])
        if not _trace_disabled():
            return _error("failed","tracing_enabled","Disable external tracing before using the research workflow.",trace=[])
        # LangGraph depends on LangSmith. Disable tracing for this specific call
        # even if a surrounding context requested it; do not modify global settings.
        from langsmith import tracing_context
        compiled = self._get_compiled()
        with tracing_context(enabled=False):
            result = compiled.invoke({"request":deepcopy(request)})
        return _validate_output(result)

    def get_graph(self):
        """Graph visualization metadata only; no model prediction or DB lookup."""
        return self._get_compiled().get_graph()


def build_mortality_graph_v3_1(database_loader=None):
    """Construct independent workflow; loader injection is for trusted test code."""
    return MortalityWorkflowV31(load_stay_features_v3_1 if database_loader is None else database_loader)


mortality_graph_v3_1 = build_mortality_graph_v3_1()


def run_mortality_v3_1(request):
    return mortality_graph_v3_1.invoke(request)


if __name__ == "__main__":
    print("MIMIC-IV V3.1 EIGHT-AGENT WORKFLOW")
    diagram = mortality_graph_v3_1.get_graph()
    print(f"Registered agents: {len(AGENT_NAMES)}")
    print(diagram.draw_mermaid())
    print("Graph compiled. No database calls or predictions performed.")
    print("Research use only.")
