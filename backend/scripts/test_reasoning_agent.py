from pprint import pprint

from app.agents.graph import mortality_graph
from app.agents.reasoning_agent import reasoning_agent


def main():

    print("\nMIMIC-IV REASONING AGENT TEST")

    initial_state = {
        "stay_id": 30000153
    }

    # Execute existing LangGraph workflow
    state = mortality_graph.invoke(initial_state)

    if state.get("error"):
        print("ERROR:", state["error"])
        return

    # Test Reasoning Agent separately
    result = reasoning_agent(state)

    if result.get("error"):
        print("ERROR:", result["error"])
        return

    print("\nREASONING ANALYSIS RESULT")
    print("-" * 40)

    pprint(result["reasoning_summary"])

    print("\nReasoning Agent test completed!")


if __name__ == "__main__":
    main()