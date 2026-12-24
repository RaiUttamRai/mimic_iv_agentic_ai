"""Live synthetic development audit; never access real patient records."""
from collections import Counter
import json

from .evidence_retrieval import retrieve_manual_evidence
from .neural_agent import NeuralGenerationAgent
from .verification_agent import verify_draft
from .symbolic_rules import RULESET_VERSION
from .test_phase_10_9_2 import SYNTHETIC_A, SYNTHETIC_B


def main():
    print("PHASE 10.9.4 — SYMBOLIC VERIFICATION AGENT")
    print("="*60)
    agent = NeuralGenerationAgent()
    print("Local-only configuration and pinned LLM: PASSED")
    print("Ruleset:", RULESET_VERSION)
    cases = [("Synthetic A", SYNTHETIC_A), ("Synthetic B", SYNTHETIC_B),
             ("Missing lactate", {**SYNTHETIC_A, "lactate_mean": None})]
    statuses = Counter()
    totals = Counter()
    for label, features in cases:
        packet = retrieve_manual_evidence(dict(features))
        draft = agent.generate(packet)
        audit = verify_draft(packet, draft).to_dict()
        statuses[audit["status"]] += 1
        totals["attempted"] += 1
        if audit["claim_count"] is not None:
            totals["parsed_drafts"] += 1
            totals["parsed_claims"] += audit["claim_count"]
            totals["violating_claims"] += audit["violating_claim_count"]
            totals["supported_claims"] += audit["supported_claim_count"]
        print("\n" + label)
        print("-"*60)
        fields = ("packet_sha256", "draft_sha256", "draft_status", "status",
                  "claim_count", "violating_claim_count", "claim_violation_rate",
                  "evidence_traceability_rate", "required_count", "raw_required_coverage",
                  "supported_required_coverage", "missing_required_ids",
                  "unsupported_required_ids", "order_matches_prompt", "verifier_wall_seconds")
        print(json.dumps({k:audit[k] for k in fields}, indent=2, ensure_ascii=False))
        print("Generation seconds:", round(draft.wall_seconds, 4))
        print("Claim rule counts:", dict(Counter(v["rule_id"] for v in audit["claim_violations"])))
        print("Report violations:", json.dumps(audit["report_violations"], ensure_ascii=False))
        print("Synthetic violation details:")
        for violation in audit["claim_violations"]:
            print(json.dumps(violation, ensure_ascii=False))
        print("Delivery:", "verified structured claims eligible" if audit["verified"] else "blocked")
    print("\nDEVELOPMENT SUMMARY")
    print("All attempts:", totals["attempted"])
    print("Verification outcomes:", dict(statuses))
    print("Parsed drafts:", totals["parsed_drafts"])
    n = totals["parsed_claims"]
    print("Parsed claims:", n)
    print("Micro claim violation rate among parsed claims:",
          totals["violating_claims"]/n if n else None)
    print("Micro evidence traceability among parsed claims:",
          totals["supported_claims"]/n if n else None)
    print("Verified draft rate across all attempts:", statuses["verified"]/len(cases))
    print("Malformed/failed attempts remain counted; claim metrics are undefined for them.")
    print("PHASE 10.9.4 SYNTHETIC AUDIT COMPLETED")
    print("No retries, correction, database, held-out cases, real patient data or reports saved.")
    print("Agreement with trusted model evidence is NOT clinical validation. Research use only.")


if __name__ == "__main__":
    main()
