
from pathlib import Path
from pprint import pprint

from app.ml.visualize_shap_v3 import (
    create_shap_visualizations
)

from scripts.test_explain_v3 import (
    PATIENT_A,
    PATIENT_B
)


def validate_outputs(result):

    required_files = [
        "waterfall_plot",
        "contribution_plot",
        "force_plot"
    ]

    for key in required_files:

        file_path = Path(result[key])

        assert file_path.exists(), (
            f"File not found: {file_path}"
        )

        assert file_path.stat().st_size > 0, (
            f"Empty file: {file_path}"
        )

        print(f"{key}: SUCCESS")


def main():

    print("\nMIMIC-IV SHAP VISUALIZATION TEST")
    print("=" * 60)

    print("\nTEST 1: PATIENT A")
    print("-" * 60)

    result_a = create_shap_visualizations(
        features=PATIENT_A,
        patient_name="patient_a"
    )

    pprint(result_a)

    validate_outputs(result_a)

    print("\nPATIENT A VISUALIZATION PASSED")

    print("\nTEST 2: PATIENT B")
    print("-" * 60)

    result_b = create_shap_visualizations(
        features=PATIENT_B,
        patient_name="patient_b"
    )

    pprint(result_b)

    validate_outputs(result_b)

    print("\nPATIENT B VISUALIZATION PASSED")

    print("\nALL SHAP VISUALIZATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
