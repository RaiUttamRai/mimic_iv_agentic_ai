
import json

from app.agents.graph import mortality_graph


def test_agent_graph():

    print("\nMIMIC-IV AGENTIC AI WORKFLOW TEST")
    print("=" * 50)

    stay_id = int(input("Enter ICU Stay ID: "))

    initial_state = {
        "stay_id": stay_id
    }

    print("\nExecuting LangGraph workflow...")

    result = mortality_graph.invoke(initial_state)

    if result.get("error"):
        print("\nWORKFLOW ERROR")
        print(result["error"])
        return

    if not result.get("prediction"):
        print("\nNo prediction was generated.")
        return

    print("\nPATIENT INFORMATION")
    print("-" * 40)

    print("ICU Stay ID:", result["stay_id"])
    print("Subject ID:", result["subject_id"])

    print("\nCLINICAL FEATURES")
    print("-" * 40)

    for key, value in result["features"].items():
        print(f"{key}: {value}")

    print("\nMORTALITY PREDICTION")
    print("-" * 40)

    print(
        json.dumps(
            result["prediction"],
            indent=4
        )
    )

    print("\nAgentic AI workflow completed successfully!")


if __name__ == "__main__":
    test_agent_graph()
