
from app.agents.test_reasoning_agent_v3_1 import fixture
from app.agents.reasoning_agent_v3_1 import build_reasoning_summary_v3_1
from app.agents.report_agent_v3_1 import build_report_v3_1
from .config import VITALS
from .evidence_retrieval import build_evidence_packet
from .test_phase_10_9_2 import SYNTHETIC_A, SYNTHETIC_B


def main():
    print("ORIGINAL V3.1 REPORT CONTRACT COMPATIBILITY")
    cases = [
        ("Synthetic A", SYNTHETIC_A, .0413107121),
        ("Synthetic B", SYNTHETIC_B, .7287023411),
        ("Missing lactate", {**SYNTHETIC_A,"lactate_mean":None}, .0222652413),
        ("All vitals missing", {**SYNTHETIC_B,**dict.fromkeys(VITALS)}, .1589044041),
        ("Empirical tail", {**SYNTHETIC_A,"lactate_mean":10}, .3),
    ]
    for label, features, probability in cases:
        assessment = fixture(features, probability)
        report = build_report_v3_1(assessment, build_reasoning_summary_v3_1(assessment))
        packet = build_evidence_packet({"workflow_status":"complete","input_mode":"manual","final_report":report})
        print(f"{label}: PASSED | facts={len(packet.llm_payload()['facts'])}")
    print("ALL FIVE UPSTREAM REPORT FIXTURE CHECKS PASSED")
    print("Mathematical fixtures only; no fitted-model inference or data access.")


if __name__=="__main__":
    main()
