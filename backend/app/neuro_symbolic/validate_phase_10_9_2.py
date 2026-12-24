"""Windows integration: existing locked V3.1 graph + local synthetic API smoke.

Run from backend: python -m app.neuro_symbolic.validate_phase_10_9_2
No database, held-out cases, model updates, saved reports, or patient prompts.
"""
from .config import OLLAMA_BASE_URL, OLLAMA_MODEL
from .evidence_retrieval import retrieve_manual_evidence, build_evidence_packet
from .llm_client import OllamaClient, verify_cloud_disabled_log
from .schemas import EvidenceIntegrityError
from .test_phase_10_9_2 import SYNTHETIC_A, SYNTHETIC_B


def main():
    print("PHASE 10.9.2 — NEURO-SYMBOLIC EVIDENCE RETRIEVAL")
    print("="*60)
    verify_cloud_disabled_log()
    print("Dedicated server cloud-disabled startup marker: PASSED")
    client=OllamaClient()
    metadata=client.verify_model()
    print("Local API:", OLLAMA_BASE_URL)
    print("Ollama version:", client.version())
    print("Model:", OLLAMA_MODEL)
    print("Model digest:", metadata["digest"])
    print("Local model fingerprint: PASSED")
    response=client.generate_json(
        'Synthetic software test. Return only a JSON object with '
        '"model_status":"working" and "research_only":true.')
    if response.content != {"model_status":"working","research_only":True} or response.content.get("research_only") is not True:
        raise RuntimeError("Synthetic API response did not match the required contract.")
    print(f"Local structured JSON generation: PASSED | wall seconds={response.wall_seconds:.3f}")
    print("Only the artificial two-field prompt was sent to Ollama.")

    print("\nACTUAL V3.1 GRAPH + EVIDENCE PACKET")
    print("-"*60)
    for label, features in (("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
                            ("Missing lactate",{**SYNTHETIC_A,"lactate_mean":None})):
        packet=retrieve_manual_evidence(dict(features))
        facts=packet.llm_payload()["facts"]
        probability=next(f["value"] for f in facts if f["kind"]=="mortality_probability")
        klass=next(f["value"] for f in facts if f["kind"]=="predicted_class")
        print(f"{label}: PASSED | p={probability:.10f} | class={klass} | facts={len(facts)}")
        print("  Evidence SHA256:",packet.sha256)
        print("  Measurements:",sum(f["kind"]=="feature_measurement" for f in facts))
        print("  Grouped SHAP:",sum(f["kind"]=="shap_contribution" for f in facts))
        print("  Quality warnings:",sum(f["kind"]=="data_quality_warning" for f in facts))
    try:
        build_evidence_packet({"workflow_status":"partial"})
    except EvidenceIntegrityError:
        print("Incomplete-report rejection: PASSED")
    else:
        raise RuntimeError("Incomplete evidence was accepted.")
    print("\nALL PHASE 10.9.2 INTEGRATION CHECKS PASSED")
    print("Synthetic only. No database queries, held-out case access, or reports saved.")
    print("Research use only. No generated clinical explanations in this phase.")


if __name__=="__main__":
    main()
