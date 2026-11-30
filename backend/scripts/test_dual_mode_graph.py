
from pprint import pprint

from app.agents.graph import mortality_graph


PATIENT_A = {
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


PATIENT_B = {
    "heart_rate_mean": 125,
    "heart_rate_min": 100,
    "heart_rate_max": 150,
    "resp_rate_mean": 30,
    "spo2_mean": 89,
    "map_mean": 60,
    "lactate_mean": 5.5,
    "creatinine_mean": 3.2,
    "hemoglobin_mean": 8.5,
    "platelets_mean": 95,
    "wbc_mean": 20.5,
}


def run_valid_test(name, initial_state, expected_mode):

    print(f"\n{name}")
    print("=" * 60)

    result = mortality_graph.invoke(initial_state)

    if result.get("error"):
        raise RuntimeError(result["error"])

    assert result["input_mode"] == expected_mode

    required_keys = [
        "features",
        "clinical_summary",
        "prediction",
        "reasoning_summary",
        "final_report",
    ]

    for key in required_keys:

        assert result.get(key), (
            f"Missing required output: {key}"
        )

    prediction = result["prediction"]
    report = result["final_report"]

    assert 0 <= prediction["mortality_probability"] <= 1

    assert (
        report["mortality_assessment"]["mortality_probability"]
        == prediction["mortality_probability"]
    )

    print("\nPREDICTION")
    pprint(prediction)

    print("\nPATIENT INFORMATION")
    pprint(report["patient_information"])

    print("\nFINAL REPORT GENERATED SUCCESSFULLY")

    print(f"{name}: PASSED")

    return result


def run_invalid_test(name, initial_state):

    print(f"\n{name}")
    print("=" * 60)

    result = mortality_graph.invoke(initial_state)

    assert result.get("error"), (
        "Expected an error but none was returned."
    )

    assert not result.get("prediction"), (
        "Invalid input generated a prediction."
    )

    assert not result.get("final_report"), (
        "Invalid input generated a report."
    )

    print("Error correctly detected:")
    print(result["error"])

    print(f"{name}: PASSED")


def main():

    print("\nMIMIC-IV DUAL MODE WORKFLOW TEST")
    print("=" * 60)

    # Test 1: Existing database patient
    database_result = run_valid_test(
        "TEST 1: DATABASE MODE",
        {"stay_id": 30000153},
        "database",
    )

    # Test 2: Manual patient A
    patient_a_result = run_valid_test(
        "TEST 2: MANUAL PATIENT A",
        {"manual_features": PATIENT_A},
        "manual",
    )

    # Test 3: Manual patient B
    patient_b_result = run_valid_test(
        "TEST 3: MANUAL PATIENT B",
        {"manual_features": PATIENT_B},
        "manual",
    )

    # Test 4: Empty input
    run_invalid_test(
        "TEST 4: EMPTY INPUT",
        {},
    )

    # Test 5: Conflicting inputs
    run_invalid_test(
        "TEST 5: CONFLICTING INPUTS",
        {
            "stay_id": 30000153,
            "manual_features": PATIENT_A,
        },
    )

    # Test 6: Invalid SpO2
    invalid_features = PATIENT_A.copy()
    invalid_features["spo2_mean"] = 150

    run_invalid_test(
        "TEST 6: INVALID CLINICAL FEATURES",
        {"manual_features": invalid_features},
    )

    # Test 7: Prediction consistency
    same_features_result = run_valid_test(
        "TEST 7: PREDICTION CONSISTENCY",
        {
            "manual_features": database_result["features"]
        },
        "manual",
    )

    database_probability = database_result[
        "prediction"
    ]["mortality_probability"]

    manual_probability = same_features_result[
        "prediction"
    ]["mortality_probability"]

    assert abs(
        database_probability - manual_probability
    ) < 0.0001, "Prediction consistency test failed."

    print("\nDatabase probability:", database_probability)
    print("Manual probability:", manual_probability)

    print("Prediction consistency test passed")

    print("\nALL DUAL MODE WORKFLOW TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
