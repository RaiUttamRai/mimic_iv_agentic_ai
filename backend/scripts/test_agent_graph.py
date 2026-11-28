
from pprint import pprint

from app.agents.graph import mortality_graph


def test_agent_graph():

    print("\nMIMIC-IV AGENTIC AI WORKFLOW TEST")
    print("=" * 60)

    # Initial user input
    initial_state = {
        "stay_id": 30000153
    }

    # Execute complete five-agent workflow
    result = mortality_graph.invoke(initial_state)

    # Check workflow errors
    if result.get("error"):
        raise RuntimeError(result["error"])

    # Verify all required agent outputs
    required_keys = [
        "stay_id",
        "subject_id",
        "features",
        "clinical_summary",
        "prediction",
        "reasoning_summary",
        "final_report"
    ]

    print("\nAGENT OUTPUT VALIDATION")
    print("-" * 60)

    for key in required_keys:

        if key not in result or result[key] is None:
            raise AssertionError(
                f"Missing required output: {key}"
            )

        print(f"{key}: SUCCESS")

    # Retrieve final report
    final_report = result["final_report"]

    # Verify report prediction matches ML prediction
    assert (
        final_report["mortality_assessment"]
        ["mortality_probability"]
        ==
        result["prediction"]["mortality_probability"]
    ), "Mortality probability mismatch"

    # Display final report
    print("\nFINAL MORTALITY ASSESSMENT REPORT")
    print("=" * 60)

    pprint(final_report, sort_dicts=False)

    print("\nALL AGENT VALIDATION CHECKS PASSED")

    print("\nAGENT WORKFLOW COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    test_agent_graph()
