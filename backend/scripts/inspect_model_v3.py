
from pathlib import Path

import joblib

from sklearn.pipeline import Pipeline

from app.ml.preprocessing_v3 import FEATURE_COLUMNS


# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Trained model location
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "v3_random_forest.joblib"
)


def main():

    print("\nV3 MODEL STRUCTURE INSPECTION")
    print("=" * 60)

    print("Model path:", MODEL_PATH)

    # Check model availability
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    # Load trained model
    model = joblib.load(MODEL_PATH)

    print("\nMODEL LOADED SUCCESSFULLY")

    print("\nMODEL TYPE")
    print("-" * 60)

    print(type(model).__name__)

    # Display original input features
    print("\nORIGINAL INPUT FEATURES")
    print("-" * 60)

    for index, feature in enumerate(
        FEATURE_COLUMNS, start=1
    ):

        print(f"{index}. {feature}")

    print(
        "\nTotal original features:",
        len(FEATURE_COLUMNS)
    )

    # Check whether model is a pipeline
    if isinstance(model, Pipeline):

        print("\nPIPELINE STEPS")
        print("-" * 60)

        for name, step in model.steps:

            print(f"Step name: {name}")
            print(f"Step type: {type(step).__name__}")
            print()

        # Extract fitted preprocessing pipeline
        preprocessor = model[:-1]

        # Extract final ML estimator
        estimator = model.steps[-1][1]

        print("\nPREPROCESSOR")
        print("-" * 60)

        print(preprocessor)

        # Inspect transformed feature names
        print("\nTRANSFORMED FEATURE NAMES")
        print("-" * 60)

        try:

            feature_names = (
                preprocessor.get_feature_names_out()
            )

            for index, feature in enumerate(
                feature_names, start=1
            ):

                print(f"{index}. {feature}")

            print(
                "\nTotal transformed features:",
                len(feature_names)
            )

        except (AttributeError, ValueError) as error:

            print(
                "Could not retrieve feature names:",
                error
            )

    else:

        estimator = model

        print("\nModel is not a sklearn Pipeline.")

    # Display final estimator
    print("\nFINAL ESTIMATOR")
    print("-" * 60)

    print(type(estimator).__name__)

    # Display classification classes
    print("\nMODEL CLASSES")
    print("-" * 60)

    print(
        getattr(estimator, "classes_", None)
    )

    # Display estimator input feature count
    print("\nNUMBER OF ESTIMATOR INPUT FEATURES")
    print("-" * 60)

    print(
        getattr(estimator, "n_features_in_", None)
    )

    # Display Random Forest configuration
    print("\nMODEL PARAMETERS")
    print("-" * 60)

    print(
        "Number of trees:",
        getattr(estimator, "n_estimators", None)
    )

    print(
        "Maximum depth:",
        getattr(estimator, "max_depth", None)
    )

    print(
        "Minimum samples per leaf:",
        getattr(estimator, "min_samples_leaf", None)
    )

    print("\nMODEL INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
