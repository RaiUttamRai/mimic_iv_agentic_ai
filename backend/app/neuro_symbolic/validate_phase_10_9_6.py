"""Live LangGraph + model + TreeSHAP + local Ollama on artificial cases."""
import json
from collections import Counter
from .neuro_symbolic_graph import neuro_symbolic_graph
from .test_phase_10_9_2 import SYNTHETIC_A,SYNTHETIC_B

def main():
    print("PHASE 10.9.6 — END-TO-END NEURO-SYMBOLIC WORKFLOW")
    print("="*60)
    print(neuro_symbolic_graph.get_graph().draw_mermaid())
    print("Graph compilation: PASSED")
    invalid = neuro_symbolic_graph.invoke({"stay_id":1})
    assert invalid.status == "rejected_input" and not invalid.trace and invalid.report is None
    print("Database/identifier request blocked before inference: PASSED")
    cases = [("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
             ("Missing lactate",{**SYNTHETIC_A,"lactate_mean":None})]
    results = []
    for label, features in cases:
        print("\n"+label,flush=True)
        result = neuro_symbolic_graph.invoke({"manual_features":dict(features)})
        summary = result.summary()
        print(json.dumps(summary,indent=2,ensure_ascii=False))
        if result.report is not None:
            assert result.status in ("verified_initial","corrected")
            print("Synthetic verified report preview:")
            print(json.dumps(result.report,indent=2,ensure_ascii=False))
        else:
            print("Delivery blocked; no fallback report.")
        results.append(summary)
    statuses = Counter(r["status"] for r in results)
    attempted = len(results)
    audited = sum(r["initial_verified"] is not None for r in results)
    initial = sum(r["initial_verified"] is True for r in results)
    corrected = statuses["corrected"]
    delivered = sum(r["delivered"] for r in results)
    print("\nDEVELOPMENT SUMMARY")
    print(json.dumps({
        "attempted_cases":attempted,"outcomes":dict(statuses),
        "initial_drafts_audited":audited,"initial_verified":initial,
        "initial_audited_nonverified":audited-initial,
        "corrected_cases":corrected,
        "correction_rate_among_audited_initial_nonverified":
            corrected/(audited-initial) if audited>initial else None,
        "final_verified_deliveries":delivered,
        "delivery_rate_all_cases":delivered/attempted,
        "non_delivery_rate_all_cases":(attempted-delivered)/attempted,
        "correction_calls":sum(r["correction_attempts"] for r in results),
        "mean_workflow_wall_seconds":sum(r["workflow_wall_seconds"] for r in results)/attempted,
    },indent=2))
    # Infrastructure failures are distinct from valid audited abstentions.
    if any(r["initial_verified"] is None or r["status"] in ("failed","rejected_input")
           or r["stop_reason"].endswith("_failed")
           or r["stop_reason"].endswith("_not_correctable")
           or r["stop_reason"]=="session_mismatch" for r in results):
        print("INTEGRATION INCOMPLETE: investigate upstream, local session or graph failures.")
    else:
        print("PHASE 10.9.6 SYNTHETIC WORKFLOW VALIDATION COMPLETED")
    print("No real database queries, held-out cases, model changes or patient reports saved.")
    print("Research use only. Verified means agreement with model-derived evidence, not clinical validity.")

if __name__ == "__main__":
    main()
