from app.agents.data_agent import data_agent


def main():

    print("\nDATA AGENT INDEPENDENT TEST")
    print("=" * 60)

    initial_state = {
        "input_mode": "database",
        "stay_id": 30000153
    }

    result = data_agent(initial_state)

    print("\nDATA AGENT OUTPUT KEYS")
    print("-" * 60)

    print(list(result.keys()))

    if result.get("error"):
        raise RuntimeError(result["error"])

    assert result.get("subject_id") is not None, (
        "subject_id is missing"
    )

    assert result.get("features"), (
        "Clinical features are missing"
    )

    print("\nsubject_id: SUCCESS")
    print("features: SUCCESS")

    print(
        "Total features:",
        len(result["features"])
    )

    print("\nDATA AGENT TEST PASSED")


if __name__ == "__main__":
    main()