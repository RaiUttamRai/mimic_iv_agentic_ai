import argparse
from copy import deepcopy
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.ml.test_predict_v3_1 import SYNTHETIC_A, SYNTHETIC_B, require
from app.agents import graph_v3_1 as graph
from app.agents import reasoning_agent_v3_1 as reasoning
from app.agents.test_reasoning_agent_v3_1 import fixture
from app.agents.state_v3_1 import MortalityGraphOutputV31

STAY = 123456789
SUBJECT = 987654321
PARTIAL = {**SYNTHETIC_A,"lactate_mean":None}
NO_VITALS = {**SYNTHETIC_A,**dict.fromkeys(quality.VITALS)}
MANUAL_TRACE = ["supervisor_agent","manual_input_agent","data_quality_agent","ml_agent",
                "explainability_agent","reasoning_agent","report_agent"]
DB_TRACE = ["supervisor_agent","data_agent",*MANUAL_TRACE[2:]]


def fake_database(stay_id):
    if stay_id == STAY:
        return {"stay_id":STAY,"subject_id":SUBJECT,**PARTIAL,"lactate_mean":float("nan")}
    if stay_id == STAY+1:
        return None
    if stay_id == STAY+2:
        return {"stay_id":STAY,"subject_id":SUBJECT,**SYNTHETIC_A}  # linkage mismatch
    if stay_id == STAY+3:
        return {"stay_id":stay_id,"subject_id":SUBJECT,**SYNTHETIC_A,"mortality_target":1}
    if stay_id == STAY+4:
        raise graph.DataLookupIntegrityError("synthetic duplicate stay")
    raise RuntimeError("synthetic connection error")


class NodeContractRunner:
    """Test only; executes node contracts sequentially, NOT LangGraph."""
    def __init__(self,loader):
        self.nodes=graph.make_nodes(loader)

    def invoke(self,request):
        if not isinstance(request,dict) or set(request)-graph.REQUEST_KEYS:
            return graph._error("rejected","invalid_request","Invalid request.",trace=[])
        state={"request":deepcopy(request)}
        node="supervisor_agent"
        while node != "end":
            state.update(self.nodes[node](state))
            if node=="supervisor_agent":
                node=graph.route_supervisor(state)
            elif node=="report_agent" or graph.check_agent_status(state)=="end":
                node="end"
            else:
                node=graph.NEXT_AGENT[node]
        return graph._validate_output({k:v for k,v in state.items()
                                      if k in MortalityGraphOutputV31.__annotations__})


def runner(loader,nodes_only):
    return NodeContractRunner(loader) if nodes_only else graph.build_mortality_graph_v3_1(loader)


def verify_success(result,mode,status="complete"):
    require(not result.get("error"),f"Unexpected graph error: {result.get('error_code')} | {result.get('error')}")
    require(result["workflow_status"]==status and result["input_mode"]==mode,"Wrong terminal status/mode")
    require(result["trace"]==(MANUAL_TRACE if mode=="manual" else DB_TRACE),"Wrong execution route")
    r=result["final_report"]
    require(r["status"]==status and r["research_only"] is True,"Wrong report status")
    m=r["mortality_assessment"]
    require(m["threshold"]==engine.THRESHOLD and
            m["predicted_class"]==int(m["mortality_probability"]>=engine.THRESHOLD),"Classification changed")
    require(r["model_information"]["model_sha256"]==engine.MODEL_SHA256,"Model provenance lost")
    require(r["model_information"]["configuration_sha256"]==engine.CONFIG_SHA256,"Config provenance lost")
    if status=="complete":
        e=r["explainability"]
        require(e["additivity_passed"] is True and e["prediction_consistency_passed"] is True
                and len(e["grouped_contributions"])==11 and len(e["detailed_contributions"])==22,
                "SHAP evidence missing")
        require(math.isclose(e["baseline_probability"]+math.fsum(x["shap_value"] for x in e["grouped_contributions"]),
                             m["mortality_probability"],abs_tol=xai.ADD_TOL,rel_tol=0),"SHAP reconstruction failed")
    else:
        require(r["explainability"]["status"]=="failed" and
                not r["explainability"]["grouped_contributions"] and
                r["clinical_features"] is None,"Partial report fabricated unavailable data")
    require(r["patient_information"]==({"stay_id":None,"subject_id":None} if mode=="manual"
                                      else {"stay_id":STAY,"subject_id":SUBJECT}),"Identifier routing mismatch")
    require(json.loads(json.dumps(result,allow_nan=False))==result,"Output not strict JSON")
    for internal in ("request","raw_features","features","prediction","assessment_v3_1","reasoning_summary"):
        require(internal not in result,"Internal state exposed in graph output")
    return r


def check_failure(result,code,status,trace):
    require(result.get("workflow_status")==status and result.get("error_code")==code
            and result.get("error"),f"Wrong failure: {result}")
    require("final_report" not in result,"Failure produced successful report")
    require(result["trace"]==trace,"Workflow did not terminate at expected node")


def run_cases(workflow,predict_call,explain_call,loader):
    for name,payload in (("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
                         ("Missing lactate",PARTIAL),("All vitals missing",NO_VITALS)):
        p0,x0,d0=predict_call.call_count,explain_call.call_count,loader.call_count
        original=deepcopy(payload)
        r=verify_success(workflow.invoke({"input_mode":"manual","manual_features":payload}),"manual")
        require(predict_call.call_count==p0+1 and explain_call.call_count==x0+1,"Not exactly one prediction and explanation")
        require(loader.call_count==d0,"Manual mode accessed database")
        require(payload==original,"Input mutated")
        if name=="Synthetic A":require(r["mortality_assessment"]["predicted_class"]==0,"Unexpected A class")
        if name=="Synthetic B":require(r["mortality_assessment"]["predicted_class"]==1,"Unexpected B class")
        print(f"{name}: PASSED | p={r['mortality_assessment']['mortality_probability']:.10f} "
              f"| class={r['mortality_assessment']['predicted_class']} | route=7 agents")
    print("One prediction, one explanation, no manual DB access: PASSED")

    p0,x0,d0=predict_call.call_count,explain_call.call_count,loader.call_count
    d=verify_success(workflow.invoke({"stay_id":STAY}),"database")
    require(predict_call.call_count==p0+1 and explain_call.call_count==x0+1 and loader.call_count==d0+1,
            "Database mode did not perform one lookup/prediction/explanation")
    m=verify_success(workflow.invoke({"manual_features":PARTIAL}),"manual")
    require(math.isclose(d["mortality_assessment"]["mortality_probability"],m["mortality_assessment"]["mortality_probability"],
                         abs_tol=xai.ADD_TOL,rel_tol=0),"Dual-mode probability mismatch")
    require(d["clinical_features"]==m["clinical_features"],"Dual-mode raw feature mismatch")
    a={r["feature"]:r["shap_value"] for r in d["explainability"]["grouped_contributions"]}
    b={r["feature"]:r["shap_value"] for r in m["explainability"]["grouped_contributions"]}
    require(a.keys()==b.keys() and all(math.isclose(a[k],b[k],abs_tol=xai.ADD_TOL,rel_tol=0) for k in a),
            "Dual-mode SHAP mismatch")
    print("Database-format branch and manual parity: PASSED (synthetic loader only)")

    invalid=[
        ({},"empty_request",["supervisor_agent"]),
        ({"stay_id":STAY,"manual_features":SYNTHETIC_A},"conflicting_inputs",["supervisor_agent"]),
        ({"input_mode":"manual","stay_id":STAY},"mode_mismatch",["supervisor_agent"]),
        ({"stay_id":True},"invalid_stay_id",["supervisor_agent"]),
        ({"stay_id":-1},"invalid_stay_id",["supervisor_agent"]),
        ({"stay_id":"123"},"invalid_stay_id",["supervisor_agent"]),
        ({"manual_features":[]},"invalid_manual_input",["supervisor_agent"]),
        ({"manual_features":{**SYNTHETIC_A,"spo2_mean":150}},"invalid_features",MANUAL_TRACE[:3]),
        ({"manual_features":dict.fromkeys(engine.FEATURE_COLUMNS)},"invalid_features",MANUAL_TRACE[:3]),
        ({"manual_features":{**SYNTHETIC_A,"lactate_mean":float("nan")}},"invalid_features",MANUAL_TRACE[:3]),
        ({"manual_features":{**SYNTHETIC_A,"mortality_target":1}},"invalid_features",MANUAL_TRACE[:3]),
        ({"manual_features":SYNTHETIC_A,"prediction":{"mortality_probability":.9}},"invalid_request",[]),
    ]
    p0,x0,d0=predict_call.call_count,explain_call.call_count,loader.call_count
    for req,code,trace in invalid:
        check_failure(workflow.invoke(req),code,"rejected",trace)
    require((p0,x0,d0)==(predict_call.call_count,explain_call.call_count,loader.call_count),
            "Invalid request reached inference or DB")
    print(f"Invalid request early termination: {len(invalid)}/{len(invalid)} PASSED")
    for offset,code,status in [(1,"stay_not_found","rejected"),(2,"database_linkage_error","failed"),
                               (3,"database_schema_error","failed"),(4,"database_integrity_error","failed"),
                               (5,"database_lookup_failed","failed")]:
        check_failure(workflow.invoke({"stay_id":STAY+offset}),code,status,DB_TRACE[:2])
    require((p0,x0)==(predict_call.call_count,explain_call.call_count),"Bad DB row reached inference")
    print("Not found, wrong linkage/schema, duplicate stay, DB failure: PASSED")

    with patch.object(quality,"get_training_reference",side_effect=quality.ReferenceIntegrityError("fixture")):
        check_failure(workflow.invoke({"manual_features":SYNTHETIC_A}),"reference_integrity_error","failed",MANUAL_TRACE[:3])
    require((p0,x0)==(predict_call.call_count,explain_call.call_count),"Unverified reference reached inference")
    with patch.object(engine,"get_predictor",side_effect=engine.ModelIntegrityError("fixture")):
        check_failure(workflow.invoke({"manual_features":SYNTHETIC_A}),"model_integrity_error","failed",MANUAL_TRACE[:4])
    require((p0,x0)==(predict_call.call_count,explain_call.call_count),"Unverified model reached inference")
    print("Reference/model integrity fail-closed: PASSED")

    p0=predict_call.call_count
    with patch.object(xai,"_explain_normalized",side_effect=xai.ExplanationError("fixture")):
        r=verify_success(workflow.invoke({"manual_features":SYNTHETIC_A}),"manual","partial")
    require(predict_call.call_count==p0+1,"SHAP failure reran prediction")
    print("SHAP failure routes to explicit partial report: PASSED")
    with patch.object(xai,"_explain_normalized",return_value={"status":"verified"}):
        check_failure(workflow.invoke({"manual_features":SYNTHETIC_A}),
                      "reasoning_integrity_error","failed",MANUAL_TRACE[:6])
    print("Contradictory explanation stops before report: PASSED")
    # Restore normal behavior and verify the same compiled graph does not carry old state.
    verify_success(workflow.invoke({"manual_features":SYNTHETIC_B}),"manual")
    check_failure(workflow.invoke({}),"empty_request","rejected",MANUAL_TRACE[:1])
    verify_success(workflow.invoke({"stay_id":STAY}),"database")
    print("Repeated requests isolated; no stale report or IDs: PASSED")


def fixture_tests(nodes_only):
    def probability(features):
        if features["heart_rate_mean"] is None:return .1589044041
        if features["lactate_mean"] is None:return .0222652413
        return .7287023411 if features["heart_rate_mean"]==125 else .0413107121

    predict=Mock(side_effect=lambda features:fixture(features,probability(features))["prediction"])
    explain=Mock(side_effect=lambda predictor,features,prediction:
                 fixture(features,prediction["mortality_probability"])["explanation"])
    fake=SimpleNamespace(predict=predict)
    ranges={k:quality.ReferenceRange(0,1,100 if k=="spo2_mean" else 1000,100)
            for k in engine.FEATURE_COLUMNS}
    ranges["lactate_mean"]=quality.ReferenceRange(.6,1.8,8.66364,100)
    reference=quality.ReferenceArtifact(ranges,reasoning.REFERENCE_CSV_SHA256,
                                        quality.REFERENCE_METADATA_SHA256,quality.REFERENCE_RUN_ID)
    loader=Mock(side_effect=fake_database)
    workflow=runner(loader,nodes_only)
    with patch.object(quality,"get_training_reference",return_value=reference), \
         patch.object(engine,"get_predictor",return_value=fake), \
         patch.object(xai,"_explain_normalized",explain):
        run_cases(workflow,predict,explain,loader)

    # Public boundary tests do not require a real LangGraph installation.
    public=graph.build_mortality_graph_v3_1(loader)
    for req in (None,[],{"request":{}},{"trace":["fake"],"manual_features":SYNTHETIC_A}):
        check_failure(public.invoke(req),"invalid_request","rejected",[])
    with patch.dict("os.environ",{"LANGSMITH_TRACING":"true"}):
        check_failure(public.invoke({"manual_features":SYNTHETIC_A}),"tracing_enabled","failed",[])
    print("Public request boundary and tracing guard: PASSED")


def actual_integration():
    print("\nACTUAL LANGGRAPH + LOCKED MODEL + SHAP")
    print("="*60)
    loader=Mock(side_effect=fake_database)
    workflow=graph.build_mortality_graph_v3_1(loader)
    require(set(graph.AGENT_NAMES).issubset(workflow.get_graph().nodes),"Missing registered graph nodes")
    predictor=engine.get_predictor()
    with patch.object(predictor,"predict",wraps=predictor.predict) as predict, \
         patch.object(xai,"_explain_normalized",wraps=xai._explain_normalized) as explain:
        run_cases(workflow,predict,explain,loader)
    print("Actual pipeline graph integration: PASSED")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--nodes-only",action="store_true")
    group.add_argument("--fixtures-only",action="store_true")
    args=parser.parse_args()
    print("\nMIMIC-IV V3.1 EIGHT-AGENT WORKFLOW TEST")
    print("="*60)
    print("Offline node contracts (not LangGraph)." if args.nodes_only else "Actual LangGraph with synthetic evidence fixtures.")
    fixture_tests(args.nodes_only)
    if args.nodes_only:
        print("\nALL OFFLINE NODE CONTRACT TESTS PASSED")
        print("Actual LangGraph and locked model/SHAP execution NOT performed.")
    elif args.fixtures_only:
        print("\nALL LANGGRAPH FIXTURE TESTS PASSED")
        print("Actual locked model/SHAP execution NOT performed.")
    else:
        actual_integration()
        print("\nALL V3.1 EIGHT-AGENT WORKFLOW TESTS PASSED")
    print("Synthetic inputs and database loader only; no real database calls, held-out prediction evaluation, model changes or reports saved.")
    print("Research use only.")


if __name__=="__main__":
    main()
