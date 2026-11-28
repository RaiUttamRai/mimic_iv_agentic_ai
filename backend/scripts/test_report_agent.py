
from pprint import pprint

from app.agents.graph import mortality_graph


def main():

    print("\nMIMIC-IV REPORT AGENT TEST")
    print("=" * 60)

    state = mortality_graph.invoke({
        "stay_id": 30000153
    })

    if state.get("error"):
        raise RuntimeError(state["error"])

    final_report = state.get("final_report")

    if not final_report:
        raise AssertionError("Final report was not generated")

    print("\nFINAL REPORT")
    print("=" * 60)

    pprint(final_report, sort_dicts=False)

    print("\nREPORT AGENT TEST COMPLETED")


if __name__ == "__main__":
    main()
