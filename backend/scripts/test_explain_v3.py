
import math

from app.ml.explain_v3 import explain_mortality_v3
from app.ml.predict_manual_v3 import predict_manual_v3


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


def test_patient(name, features):

    print(f"\n{name}")
    print("=" * 60)

    # Existing mortality prediction
    prediction = predict_manual_v3(features)

    # Generate SHAP explanation
    explanation = explain_mortality_v3(features)

    print("\nPREDICTION SUMMARY")
    print("-" * 60)

    print(
        "Model probability:",
        prediction["mortality_probability"]
    )

    print(
        "SHAP probability:",
        explanation["mortality_probability"]
    )

    print(
        "SHAP baseline:",
        explanation["base_probability"]
    )

    print(
        "Reconstructed probability:",
        explanation["reconstructed_probability"]
    )

    print(
        "Additivity error:",
        explanation["additivity_error"]
    )

    print("\nFEATURE COUNTS")
    print("-" * 60)

    print(
        "Original features:",
        explanation["original_feature_count"]
    )

    print(
        "Transformed features:",
        explanation["transformed_feature_count"]
    )

    print("\nGROUPED SHAP CONTRIBUTIONS")
    print("-" * 60)

    for item in explanation[
        "grouped_contributions"
    ]:

        print(
            f"{item['feature']:25s} "
            f"{item['contribution_percentage_points']:+9.4f} pp "
            f"{item['direction']}"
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

    # Validation 1: Feature counts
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

    # Validation 2: SHAP additivity
    assert explanation["additivity_passed"]

    # Validation 3: Prediction consistency
    assert math.isclose(
        prediction["mortality_probability"],
        explanation["mortality_probability"],
        abs_tol=0.00005,
        rel_tol=0
    )

    # Validation 4: Grouped contribution consistency
    grouped_total = sum(
        item["shap_value"]
        for item in explanation[
            "grouped_contributions"
        ]
    )

    detailed_total = sum(
        item["shap_value"]
        for item in explanation[
            "detailed_contributions"
        ]
    )

    assert math.isclose(
        grouped_total,
        detailed_total,
        abs_tol=1e-8,
        rel_tol=0
    )

    print(f"\n{name}: ALL CHECKS PASSED")


def test_missing_feature():

    print("\nTEST 3: MISSING MEASUREMENT")
    print("=" * 60)

    features = PATIENT_A.copy()

    # Simulate unavailable lactate measurement
    features["lactate_mean"] = None

    explanation = explain_mortality_v3(
        features
    )

    lactate = next(
        item
        for item in explanation[
            "grouped_contributions"
        ]
        if item["feature"] == "lactate_mean"
    )

    assert lactate["is_missing"] is True

    assert lactate["original_value"] is None

    assert explanation["additivity_passed"]

    print(
        "Lactate missing:",
        lactate["is_missing"]
    )

    print(
        "Numerical contribution:",
        lactate["value_contribution"]
    )

    print(
        "Missing indicator contribution:",
        lactate["missing_indicator_contribution"]
    )

    print(
        "Total contribution:",
        lactate["shap_value"]
    )

    print("\nMISSING MEASUREMENT TEST PASSED")


def main():

    print("\nMIMIC-IV SHAP EXPLANATION TEST")
    print("=" * 60)

    test_patient(
        "TEST 1: PATIENT A",
        PATIENT_A
    )

    test_patient(
        "TEST 2: PATIENT B",
        PATIENT_B
    )

    test_missing_feature()

    print("\nALL SHAP EXPLANATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
