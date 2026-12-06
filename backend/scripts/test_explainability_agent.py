
from app.agents.explainability_agent import (
    explainability_agent
)

from app.ml.predict_manual_v3 import (
    predict_manual_v3
)

from app.ml.predict_v3 import MortalityPredictor

from scripts.test_explain_v3 import (
    PATIENT_A,
    PATIENT_B
)


def validate_explanation(result):

    assert "error" not in result, result.get("error")

    assert "explanation_summary" in result

    explanation = result["explanation_summary"]

    assert explanation["additivity_passed"]

    assert explanation[
        "prediction_consistency_passed"
    ]

    assert explanation[
        "original_feature_count"
    ] == 11

    assert explanation[
        "transformed_feature_count"
    ] == 22

    assert len(
        explanation["grouped_contributions"]
    ) == 11

    assert len(
        explanation["detailed_contributions"]
    ) == 22

    return explanation


def test_patient(name, features):

    print(f"\n{name}")
    print("=" * 60)

    # Generate existing ML prediction
    prediction = predict_manual_v3(features)

    # Simulate LangGraph state
    state = {
        "input_mode": "manual",
        "features": features,
        "prediction": prediction
    }

    # Execute Explainability Agent
    result = explainability_agent(state)

    explanation = validate_explanation(result)

    print("\nEXPLANATION SUMMARY")
    print("-" * 60)

    print(
        "Explanation method:",
        explanation["explanation_method"]
    )

    print(
        "Baseline:",
        explanation["base_percentage"],
        "%"
    )

    print(
        "Mortality prediction:",
        explanation["mortality_percentage"],
        "%"
    )

    print(
        "Net contribution:",
        explanation[
            "net_contribution_percentage_points"
        ],
        "pp"
    )

    print(
        "Strongest feature:",
        explanation["strongest_feature"]["feature"]
    )

    print("\nTOP INCREASING FEATURES")
    print("-" * 60)

    for item in explanation[
        "top_increasing_features"
    ]:

        print(
            item["feature"],
            item["contribution_percentage_points"]
        )

    print("\nTOP DECREASING FEATURES")
    print("-" * 60)

    for item in explanation[
        "top_decreasing_features"
    ]:

        print(
            item["feature"],
            item["contribution_percentage_points"]
        )

    print("\nINTERPRETATION")
    print("-" * 60)

    print(explanation["interpretation"])

    print(f"\n{name}: PASSED")


def test_missing_features():

    print("\nTEST 3: MISSING FEATURES")
    print("=" * 60)

    state = {
        "prediction": predict_manual_v3(
            PATIENT_A
        )
    }

    result = explainability_agent(state)

    assert "error" in result

    assert "explanation_summary" not in result

    print(result)

    print("MISSING FEATURES TEST PASSED")


def test_missing_prediction():

    print("\nTEST 4: MISSING PREDICTION")
    print("=" * 60)

    state = {
        "features": PATIENT_A
    }

    result = explainability_agent(state)

    assert "error" in result

    assert "explanation_summary" not in result

    print(result)

    print("MISSING PREDICTION TEST PASSED")


def test_inconsistent_prediction():

    print("\nTEST 5: INCONSISTENT PREDICTION")
    print("=" * 60)

    prediction = predict_manual_v3(
        PATIENT_A
    )

    # Intentionally change probability
    prediction["mortality_probability"] = 0.99

    state = {
        "features": PATIENT_A,
        "prediction": prediction
    }

    result = explainability_agent(state)

    assert "error" in result

    assert "explanation_summary" not in result

    print(result)

    print("INCONSISTENT PREDICTION TEST PASSED")


def test_missing_measurement():

    print("\nTEST 6: MISSING MEASUREMENT")
    print("=" * 60)

    features = PATIENT_A.copy()

    # Simulate missing database measurement
    features["lactate_mean"] = None

    predictor = MortalityPredictor()

    prediction = predictor.predict(features)

    state = {
        "input_mode": "database",
        "features": features,
        "prediction": prediction
    }

    result = explainability_agent(state)

    explanation = validate_explanation(result)

    lactate = next(
        item
        for item in explanation[
            "grouped_contributions"
        ]
        if item["feature"] == "lactate_mean"
    )

    assert lactate["is_missing"] is True

    assert lactate["original_value"] is None

    print("Lactate missing:", lactate["is_missing"])

    print(
        "Lactate contribution:",
        lactate["contribution_percentage_points"],
        "pp"
    )

    print("MISSING MEASUREMENT TEST PASSED")


def test_previous_agent_error():

    print("\nTEST 7: PREVIOUS AGENT ERROR")
    print("=" * 60)

    state = {
        "error": "Data Agent failed."
    }

    result = explainability_agent(state)

    assert result["error"] == "Data Agent failed."

    assert "explanation_summary" not in result

    print(result)

    print("PREVIOUS AGENT ERROR TEST PASSED")


def main():

    print("\nEXPLAINABILITY AGENT TEST")
    print("=" * 60)

    test_patient(
        "TEST 1: PATIENT A",
        PATIENT_A
    )

    test_patient(
        "TEST 2: PATIENT B",
        PATIENT_B
    )

    test_missing_features()

    test_missing_prediction()

    test_inconsistent_prediction()

    test_missing_measurement()

    test_previous_agent_error()

    print("\nALL EXPLAINABILITY AGENT TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
