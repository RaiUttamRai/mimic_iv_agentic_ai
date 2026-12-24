"""Live development test: actual V3.1 synthetic packets and pinned local LLM.

No held-out cases, real patient data, clinical report publication or corrections.
Raw drafts are printed only for the explicitly artificial fixtures below.
A syntactically valid draft is NOT a verified or clinically valid report.
"""
import json

from .evidence_retrieval import retrieve_manual_evidence
from .neural_agent import NeuralGenerationAgent, DRAFT_OPTIONS
from .prompt_templates import required_evidence_ids
from .test_phase_10_9_2 import SYNTHETIC_A,SYNTHETIC_B


def main():
    print("PHASE 10.9.3 — NEURAL GENERATION AGENT")
    print("="*60)
    agent=NeuralGenerationAgent()
    print("Local-only configuration and pinned LLM: PASSED")
    print("Ollama version:",agent.server_version)
    print("Draft options:",json.dumps(DRAFT_OPTIONS,sort_keys=True))
    cases=[("Synthetic A",SYNTHETIC_A),("Synthetic B",SYNTHETIC_B),
           ("Missing lactate",{**SYNTHETIC_A,"lactate_mean":None})]
    counts={}
    for label,features in cases:
        packet=retrieve_manual_evidence(dict(features))
        draft=agent.generate(packet)
        print("\n"+label)
        print("-"*60)
        print("Required evidence IDs:",", ".join(required_evidence_ids(packet)))
        print(json.dumps(draft.metadata(),indent=2,ensure_ascii=False))
        print("UNVERIFIED SYNTHETIC DRAFT:")
        print(draft.raw_response if draft.raw_response is not None else "(no response)")
        counts[draft.status]=counts.get(draft.status,0)+1
    print("\nDEVELOPMENT SUMMARY")
    print(json.dumps(counts,sort_keys=True))
    print("All attempted cases counted. No automatic retries or corrections.")
    if counts.get("draft_generated",0)!=len(cases):
        print("Some outputs did not satisfy the syntax contract. Review before freezing the protocol.")
    else:
        print("ALL THREE SYNTHETIC DRAFTS PARSED.")
    print("Claim correctness and coverage have NOT been verified.")
    print("Research use only. Do not disclose raw real patient outputs.")


if __name__=="__main__":
    main()
