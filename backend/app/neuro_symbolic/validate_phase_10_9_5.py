"""Live synthetic development test; no patient data or held-out access."""
import argparse
from collections import Counter
import json

from .evidence_retrieval import retrieve_manual_evidence
from .neural_agent import NeuralGenerationAgent, DRAFT_OPTIONS
from .correction_agent import BoundedCorrectionAgent
from .correction_prompts import MAX_CORRECTIONS, CORRECTION_PROMPT_VERSION
from .symbolic_rules import RULESET_VERSION
from .test_phase_10_9_2 import SYNTHETIC_A, SYNTHETIC_B


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-drafts", action="store_true",
                        help="Print raw artificial drafts only; never reuse on real cases.")
    args = parser.parse_args()
    print("PHASE 10.9.5 — BOUNDED CORRECTION AND ABSTENTION")
    print("="*60)
    neural = NeuralGenerationAgent()
    correction = BoundedCorrectionAgent(neural)
    print("Local-only configuration and pinned LLM: PASSED")
    print("Ruleset:", RULESET_VERSION)
    print("Correction prompt:", CORRECTION_PROMPT_VERSION)
    print("Maximum correction calls per case:", MAX_CORRECTIONS)
    print("Generation settings:", json.dumps(DRAFT_OPTIONS, sort_keys=True))
    cases = [("Synthetic A", SYNTHETIC_A), ("Synthetic B", SYNTHETIC_B),
             ("Missing lactate", {**SYNTHETIC_A, "lactate_mean": None})]
    results = []
    for label, features in cases:
        print("\n" + label, flush=True)
        print("-"*60, flush=True)
        packet = retrieve_manual_evidence(dict(features))
        initial = neural.generate(packet)
        outcome = correction.correct(packet, initial)
        summary = outcome.summary()
        results.append(summary)
        for attempt in outcome.attempts:
            a = attempt.audit.to_dict()
            print(json.dumps(attempt.summary(), ensure_ascii=False, indent=2))
            print("Rule counts:", dict(Counter(v["rule_id"] for v in a["claim_violations"])))
            print("Report rule codes:", [v["rule_id"] for v in a["report_violations"]])
            if args.show_drafts:
                print("RAW SYNTHETIC ATTEMPT:")
                print(attempt.draft.raw_response if attempt.draft.raw_response is not None else "(no response)")
        print("Outcome:", outcome.status)
        print("Stop reason:", outcome.stop_reason)
        print("Delivery:", "verified structured claims eligible" if outcome.delivered_claims is not None else "abstained")
        print("Correction-stage seconds:", round(summary["correction_wall_seconds"],4))
        print("Generation + verification + correction seconds (excluding evidence retrieval):",
              round(summary["total_workflow_seconds_excluding_evidence_retrieval"],4))

    initial_verified = sum(r["initial_verified"] for r in results)
    initial_nonverified = len(results) - initial_verified
    corrected = sum(r["status"]=="corrected" for r in results)
    delivered = sum(r["delivered"] for r in results)
    abstained = sum(r["status"]=="abstained" for r in results)
    print("\nDEVELOPMENT SUMMARY")
    print(json.dumps({
        "attempted_cases":len(results),
        "initial_verified":initial_verified,
        "initial_nonverified":initial_nonverified,
        "corrected_cases":corrected,
        "correction_calls":sum(r["correction_attempts"] for r in results),
        "correction_rate_among_initial_nonverified":
            corrected/initial_nonverified if initial_nonverified else None,
        "final_verified_deliveries":delivered,
        "final_delivery_rate":delivered/len(results),
        "abstained_cases":abstained,
        "abstention_rate":abstained/len(results),
        "mean_additional_stage_seconds_including_initial_audit":
            sum(r["correction_wall_seconds"] for r in results)/len(results),
    }, indent=2))
    print("All cases retained, including malformed responses and abstentions.")
    print("PHASE 10.9.5 SYNTHETIC VALIDATION COMPLETED")
    print("Not a held-out experiment. No model retraining, threshold changes, database queries or reports saved.")
    print("Agreement with trusted model evidence is NOT clinical validation. Research use only.")


if __name__ == "__main__":
    main()
