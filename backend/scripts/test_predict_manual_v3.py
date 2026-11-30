
from pprint import pprint

from app.ml.predict_manual_v3 import predict_manual_v3


def main():

    print("\nMANUAL MORTALITY PREDICTION TEST")
    print("=" * 60)

    # Synthetic patient A
    patient_a = {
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

    # Synthetic patient B
    patient_b = {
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

    patients = {
        "Patient A": patient_a,
        "Patient B": patient_b,
    }

    # Test valid clinical features
    for patient_name, features in patients.items():

        print(f"\n{patient_name.upper()}")
        print("-" * 60)

        print("\nINPUT FEATURES")
        pprint(features)

        prediction = predict_manual_v3(features)

        print("\nMORTALITY PREDICTION")
        pprint(prediction)

        # Validate probability
        assert (
            0 <= prediction["mortality_probability"] <= 1
        ), "Invalid mortality probability"

        assert prediction["predicted_class"] in [0, 1]

        print("\nPrediction test passed")

    # Test invalid input
    print("\nINVALID INPUT TEST")
    print("-" * 60)

    invalid_patient = patient_a.copy()

    invalid_patient["spo2_mean"] = 150

    try:
        predict_manual_v3(invalid_patient)

    except ValueError as error:

        print("Validation correctly rejected input:")
        print(error)

    else:
        raise AssertionError(
            "Invalid input was not rejected"
        )

    print("\nALL MANUAL PREDICTION TESTS PASSED")


if __name__ == "__main__":
    main()
