from pprint import pprint

from app.agents.graph import mortality_graph


def main():

    print("\nMIMIC-IV AGENTIC AI WORKFLOW TEST")

    stay_id = 30000153

    initial_state = {
        "stay_id": stay_id
    }

    result = mortality_graph.invoke(initial_state)

    if result.get("error"):
        print("ERROR:", result["error"])
        return

    print("\nPATIENT INFORMATION")
    print("-" * 40)

    print("ICU Stay ID:", result.get("stay_id"))
    print("Subject ID:", result.get("subject_id"))

    print("\nCLINICAL FEATURES")
    print("-" * 40)

    pprint(result.get("features"))

    print("\nCLINICAL ANALYSIS")
    print("-" * 40)

    pprint(result.get("clinical_summary"))

    print("\nMORTALITY PREDICTION")
    print("-" * 40)

    pprint(result.get("prediction"))

    print("\nAGENT WORKFLOW COMPLETED")


if __name__ == "__main__":
    main()