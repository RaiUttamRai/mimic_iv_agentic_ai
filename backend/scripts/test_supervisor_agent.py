
from pprint import pprint

from app.agents.supervisor_agent import supervisor_agent
from app.agents.manual_input_agent import manual_input_agent


def main():

    print("\nSUPERVISOR AGENT TEST")
    print("=" * 60)

    # Synthetic clinical measurements
    manual_features = {
        "heart_rate_mean": 80,
        "heart_rate_min": 65,
        "heart_rate_max": 95,
        "resp_rate_mean": 16,
        "spo2_mean": 98,
        "map_mean": 85,
        "lactate_mean": 1.2,
        "creatinine_mean": 0.9,
        "hemoglobin_mean": 13.5,
        "platelets_mean": 250,
        "wbc_mean": 7.5,
    }

    # Test 1: Database prediction
    print("\nTEST 1: DATABASE MODE")
    print("-" * 60)

    database_state = {
        "stay_id": 30000153
    }

    result = supervisor_agent(database_state)

    pprint(result)

    assert result["input_mode"] == "database"
    assert result["supervisor_decision"] == "data_agent"

    print("Database routing test passed")

    # Test 2: Manual prediction
    print("\nTEST 2: MANUAL MODE")
    print("-" * 60)

    manual_state = {
        "manual_features": manual_features
    }

    result = supervisor_agent(manual_state)

    pprint(result)

    assert result["input_mode"] == "manual"

    assert (
        result["supervisor_decision"]
        == "manual_input_agent"
    )

    print("Manual routing test passed")

    # Test 3: Manual Input Agent
    print("\nTEST 3: MANUAL INPUT VALIDATION")
    print("-" * 60)

    manual_state.update(result)

    result = manual_input_agent(manual_state)

    pprint(result)

    assert "error" not in result
    assert len(result["features"]) == 11

    print("Manual feature validation passed")

    # Test 4: Empty input
    print("\nTEST 4: EMPTY INPUT")
    print("-" * 60)

    result = supervisor_agent({})

    pprint(result)

    assert "error" in result
    assert result["supervisor_decision"] == "end"

    print("Empty input test passed")

    # Test 5: Conflicting inputs
    print("\nTEST 5: CONFLICTING INPUTS")
    print("-" * 60)

    result = supervisor_agent({
        "stay_id": 30000153,
        "manual_features": manual_features
    })

    pprint(result)

    assert "error" in result
    assert result["supervisor_decision"] == "end"

    print("Conflicting input test passed")

    # Test 6: Invalid clinical measurements
    print("\nTEST 6: INVALID CLINICAL FEATURES")
    print("-" * 60)

    invalid_features = manual_features.copy()
    invalid_features["spo2_mean"] = 150

    result = manual_input_agent({
        "manual_features": invalid_features
    })

    pprint(result)

    assert "error" in result

    print("Invalid clinical feature test passed")

    print("\nALL SUPERVISOR AND INPUT AGENT TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
