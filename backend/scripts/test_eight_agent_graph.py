
import math

from app.agents.graph import mortality_graph


# ============================================================
# SYNTHETIC PATIENT DATA
# ============================================================

PATIENT_A = {
    "heart_rate_mean": 80.0,
    "heart_rate_min": 65.0,
    "heart_rate_max": 95.0,
    "resp_rate_mean": 16.0,
    "spo2_mean": 98.0,
    "map_mean": 85.0,
    "lactate_mean": 1.2,
    "creatinine_mean": 0.9,
    "hemoglobin_mean": 13.5,
    "platelets_mean": 250.0,
    "wbc_mean": 7.5
}


PATIENT_B = {
    "heart_rate_mean": 125.0,
    "heart_rate_min": 100.0,
    "heart_rate_max": 150.0,
    "resp_rate_mean": 30.0,
    "spo2_mean": 89.0,
    "map_mean": 60.0,
    "lactate_mean": 5.5,
    "creatinine_mean": 3.2,
    "hemoglobin_mean": 8.5,
    "platelets_mean": 95.0,
    "wbc_mean": 20.5
}


# ============================================================
# EXECUTE WORKFLOW WITH DEBUGGING
# ============================================================

def execute_workflow(input_state):

    result = dict(input_state)

    executed_agents = []

    print("\nWORKFLOW EXECUTION")
    print("-" * 60)

    # Stream each agent's state update
    for event in mortality_graph.stream(
        input_state,
        stream_mode="updates"
    ):

        for agent_name, output in event.items():

            executed_agents.append(agent_name)

            print(f"\nAgent executed: {agent_name}")

            if isinstance(output, dict):

                print(
                    "Output keys:",
                    list(output.keys())
                )

                if output.get("error"):

                    print(
                        "Agent error:",
                        output["error"]
                    )

    # Retrieve the actual final graph state.
    # A separate invocation is avoided by using
    # stream_mode="values" in the function below.
    return executed_agents


def run_workflow(input_state):

    result = {}

    print("\nWORKFLOW STATE TRACKING")
    print("-" * 60)

    # Track the complete shared state after each step
    for current_state in mortality_graph.stream(
        input_state,
        stream_mode="values"
    ):

        result = dict(current_state)

        print("\nAvailable state keys:")
        print(list(result.keys()))

        print(
            "SHAP explanation available:",
            bool(result.get("explanation_summary"))
        )

        if result.get("error"):

            print(
                "Workflow error:",
                result["error"]
            )

    print("\nFINAL STATE DEBUGGING")
    print("-" * 60)

    print("Final state keys:")
    print(list(result.keys()))

    explanation = result.get("explanation_summary")

    print(
        "Explanation type:",
        type(explanation).__name__
    )

    if isinstance(explanation, dict):

        print(
            "Explanation keys:",
            list(explanation.keys())
        )

    return result


# ============================================================
# VALIDATE COMPLETE WORKFLOW
# ============================================================

def validate_workflow(result):

    print("\nAGENT OUTPUT VALIDATION")
    print("-" * 60)

    # Display errors before raising an assertion
    if result.get("error"):

        print("WORKFLOW FAILED")

        print(
            "Error:",
            result["error"]
        )

        print(
            "Available state keys:",
            list(result.keys())
        )

        raise AssertionError(
            result["error"]
        )

    required_outputs = [
        "input_mode",
        "supervisor_decision",
        "features",
        "clinical_summary",
        "prediction",
        "explanation_summary",
        "reasoning_summary",
        "final_report"
    ]

    for key in required_outputs:

        assert key in result, (
            f"Missing required output: {key}"
        )

        assert result[key] is not None, (
            f"Output is None: {key}"
        )

        print(f"{key}: SUCCESS")

    prediction = result["prediction"]

    explanation = result["explanation_summary"]

    reasoning = result["reasoning_summary"]

    report = result["final_report"]

    # --------------------------------------------------------
    # SHAP validation
    # --------------------------------------------------------

    print("\nSHAP VALIDATION")
    print("-" * 60)

    assert explanation["additivity_passed"], (
        "SHAP additivity validation failed."
    )

    assert explanation[
        "prediction_consistency_passed"
    ], (
        "SHAP prediction consistency failed."
    )

    assert len(
        explanation["grouped_contributions"]
    ) == 11, (
        "Expected 11 grouped features."
    )

    assert len(
        explanation["detailed_contributions"]
    ) == 22, (
        "Expected 22 transformed features."
    )

    print("SHAP additivity: PASSED")
    print("Prediction consistency: PASSED")
    print("Original feature count: PASSED")
    print("Transformed feature count: PASSED")

    # --------------------------------------------------------
    # Probability validation
    # --------------------------------------------------------

    assert math.isclose(
        prediction["mortality_probability"],
        explanation["mortality_probability"],
        abs_tol=0.000050001,
        rel_tol=0
    ), (
        "ML and SHAP probabilities do not match."
    )

    assert math.isclose(
        explanation["mortality_probability"],
        explanation["reconstructed_probability"],
        abs_tol=1e-6,
        rel_tol=0
    ), (
        "SHAP reconstructed probability does not match."
    )

    print("Probability reconstruction: PASSED")

    # --------------------------------------------------------
    # Reasoning validation
    # --------------------------------------------------------

    print("\nREASONING VALIDATION")
    print("-" * 60)

    assert reasoning["predicted_class"] == (
        prediction["predicted_class"]
    )

    assert math.isclose(
        reasoning["mortality_probability"],
        explanation["mortality_probability"],
        abs_tol=1e-8,
        rel_tol=0
    )

    assert "interpretation" in reasoning

    assert "shap_evidence" in reasoning

    print("Reasoning probability: PASSED")
    print("Reasoning classification: PASSED")
    print("SHAP supporting evidence: PASSED")

    # --------------------------------------------------------
    # Report validation
    # --------------------------------------------------------

    print("\nREPORT VALIDATION")
    print("-" * 60)

    assert "explainability" in report

    assert "clinical_assessment" in report

    assert "mortality_assessment" in report

    assert "reasoning" in report

    assert "limitations" in report

    assert "disclaimer" in report

    assert report["explainability"][
        "additivity_passed"
    ]

    assert report["explainability"][
        "grouped_contributions"
    ] == explanation["grouped_contributions"]

    assert report["mortality_assessment"][
        "mortality_probability"
    ] == prediction["mortality_probability"]

    assert report["input_mode"] == (
        result["input_mode"]
    )

    print("Clinical assessment: PASSED")
    print("Mortality assessment: PASSED")
    print("Explainability report: PASSED")
    print("Reasoning report: PASSED")
    print("Research disclaimer: PASSED")

    # --------------------------------------------------------
    # Display final prediction
    # --------------------------------------------------------

    print("\nFINAL PREDICTION")
    print("-" * 60)

    print(
        "Input mode:",
        result["input_mode"]
    )

    print(
        "Model version:",
        prediction["model_version"]
    )

    print(
        "Mortality probability:",
        prediction["mortality_probability"]
    )

    print(
        "Mortality percentage:",
        prediction["mortality_percentage"],
        "%"
    )

    print(
        "Classification threshold:",
        prediction["threshold"]
    )

    print(
        "Predicted class:",
        prediction["predicted_class"]
    )

    print(
        "SHAP baseline:",
        explanation["base_percentage"],
        "%"
    )

    print(
        "Strongest contributor:",
        explanation["strongest_feature"]["feature"]
    )

    print(
        "Additivity error:",
        explanation["additivity_error"]
    )

    print(
        "Additivity passed:",
        explanation["additivity_passed"]
    )

    # --------------------------------------------------------
    # Display SHAP contributions
    # --------------------------------------------------------

    print("\nGROUPED SHAP CONTRIBUTIONS")
    print("-" * 60)

    for item in explanation["grouped_contributions"]:

        print(
            f"{item['feature']:25s} "
            f"{item['contribution_percentage_points']:+.4f} pp"
        )

    # --------------------------------------------------------
    # Display reasoning
    # --------------------------------------------------------

    print("\nFINAL REASONING")
    print("-" * 60)

    print(reasoning["interpretation"])

    print("\nALL WORKFLOW VALIDATIONS PASSED")

    return report


# ============================================================
# TEST 1: DATABASE MODE
# ============================================================

def test_database_mode():

    print("\nTEST 1: DATABASE MODE")
    print("=" * 60)

    result = run_workflow({
        "input_mode": "database",
        "stay_id": 30000153
    })

    report = validate_workflow(result)

    assert result["input_mode"] == "database"

    assert result["supervisor_decision"] == "data_agent"

    assert report["patient_information"][
        "stay_id"
    ] == 30000153

    assert report["patient_information"][
        "subject_id"
    ] is not None

    print("\nDATABASE MODE TEST PASSED")

    return result


# ============================================================
# TEST 2 AND 3: MANUAL MODE
# ============================================================

def test_manual_mode(
    name,
    features,
    expected_class
):

    print(f"\n{name}")
    print("=" * 60)

    result = run_workflow({
        "input_mode": "manual",
        "manual_features": features.copy()
    })

    report = validate_workflow(result)

    assert result["input_mode"] == "manual"

    assert result["supervisor_decision"] == (
        "manual_input_agent"
    )

    assert result["prediction"][
        "predicted_class"
    ] == expected_class

    assert report["patient_information"][
        "stay_id"
    ] is None

    assert report["patient_information"][
        "subject_id"
    ] is None

    print(f"\n{name}: PASSED")

    return result


# ============================================================
# TEST 4: INVALID MANUAL INPUT
# ============================================================

def test_invalid_manual_input():

    print("\nTEST 4: INVALID MANUAL INPUT")
    print("=" * 60)

    features = PATIENT_A.copy()

    # Invalid oxygen saturation
    features["spo2_mean"] = 150

    result = run_workflow({
        "input_mode": "manual",
        "manual_features": features
    })

    assert result.get("error")

    assert "prediction" not in result

    assert "explanation_summary" not in result

    assert "final_report" not in result

    print(
        "Expected error:",
        result["error"]
    )

    print("INVALID MANUAL INPUT TEST PASSED")


# ============================================================
# TEST 5: EMPTY INPUT
# ============================================================

def test_empty_input():

    print("\nTEST 5: EMPTY INPUT")
    print("=" * 60)

    result = run_workflow({})

    assert result.get("error")

    assert "prediction" not in result

    assert "final_report" not in result

    print(
        "Expected error:",
        result["error"]
    )

    print("EMPTY INPUT TEST PASSED")


# ============================================================
# TEST 6: CONFLICTING INPUT
# ============================================================

def test_conflicting_input():

    print("\nTEST 6: CONFLICTING INPUT")
    print("=" * 60)

    result = run_workflow({
        "stay_id": 30000153,
        "manual_features": PATIENT_A.copy()
    })

    assert result.get("error")

    assert "prediction" not in result

    assert "final_report" not in result

    print(
        "Expected error:",
        result["error"]
    )

    print("CONFLICTING INPUT TEST PASSED")


# ============================================================
# TEST 7: DUAL-MODE PREDICTION AND SHAP CONSISTENCY
# ============================================================

def test_prediction_consistency(database_result):

    print("\nTEST 7: DUAL-MODE SHAP CONSISTENCY")
    print("=" * 60)

    database_features = database_result[
        "features"
    ].copy()

    # Manual mode currently requires complete finite values.
    # Do not silently replace missing database measurements.
    for feature, value in database_features.items():

        try:
            valid = (
                value is not None
                and math.isfinite(float(value))
            )

        except (TypeError, ValueError):

            valid = False

        if not valid:

            raise AssertionError(
                f"Cannot compare manual and database modes: "
                f"{feature} is missing or non-finite."
            )

    manual_result = run_workflow({
        "input_mode": "manual",
        "manual_features": database_features
    })

    validate_workflow(manual_result)

    database_prediction = database_result[
        "prediction"
    ]

    manual_prediction = manual_result[
        "prediction"
    ]

    database_explanation = database_result[
        "explanation_summary"
    ]

    manual_explanation = manual_result[
        "explanation_summary"
    ]

    # Compare ML predictions
    assert math.isclose(
        database_prediction["mortality_probability"],
        manual_prediction["mortality_probability"],
        abs_tol=1e-8,
        rel_tol=0
    )

    assert database_prediction["predicted_class"] == (
        manual_prediction["predicted_class"]
    )

    # Compare SHAP probabilities
    assert math.isclose(
        database_explanation["mortality_probability"],
        manual_explanation["mortality_probability"],
        abs_tol=1e-8,
        rel_tol=0
    )

    # Compare SHAP baselines
    assert math.isclose(
        database_explanation["base_probability"],
        manual_explanation["base_probability"],
        abs_tol=1e-8,
        rel_tol=0
    )

    # Compare grouped SHAP contributions
    database_values = {
        item["feature"]: item["shap_value"]

        for item in database_explanation[
            "grouped_contributions"
        ]
    }

    manual_values = {
        item["feature"]: item["shap_value"]

        for item in manual_explanation[
            "grouped_contributions"
        ]
    }

    assert database_values.keys() == (
        manual_values.keys()
    )

    print("\nFEATURE CONTRIBUTION COMPARISON")
    print("-" * 60)

    for feature in database_values:

        assert math.isclose(
            database_values[feature],
            manual_values[feature],
            abs_tol=1e-8,
            rel_tol=0
        ), (
            f"SHAP contribution mismatch: {feature}"
        )

        print(f"{feature}: MATCHED")

    print("\nDatabase probability:")

    print(
        database_prediction["mortality_probability"]
    )

    print("Manual probability:")

    print(
        manual_prediction["mortality_probability"]
    )

    print("\nPrediction consistency: PASSED")

    print("SHAP contribution consistency: PASSED")

    print("DUAL-MODE SHAP CONSISTENCY PASSED")


# ============================================================
# MAIN TEST FUNCTION
# ============================================================

def main():

    print("\nMIMIC-IV EIGHT-AGENT WORKFLOW TEST")
    print("=" * 60)

    # Test 1
    database_result = test_database_mode()

    # Test 2
    test_manual_mode(
        "TEST 2: PATIENT A",
        PATIENT_A,
        expected_class=0
    )

    # Test 3
    test_manual_mode(
        "TEST 3: PATIENT B",
        PATIENT_B,
        expected_class=1
    )

    # Test 4
    test_invalid_manual_input()

    # Test 5
    test_empty_input()

    # Test 6
    test_conflicting_input()

    # Test 7
    test_prediction_consistency(
        database_result
    )

    print("\n" + "=" * 60)

    print("ALL EIGHT-AGENT WORKFLOW TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()
