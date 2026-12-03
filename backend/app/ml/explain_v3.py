
from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from app.ml.predict_v3 import MortalityPredictor
from app.ml.preprocessing_v3 import FEATURE_COLUMNS


class MortalityExplainer:

    def __init__(self):

        # Load existing trained pipeline
        self.predictor = MortalityPredictor()
        self.pipeline = self.predictor.model

        # Extract fitted preprocessing steps
        self.preprocessor = self.pipeline[:-1]

        # Extract trained Random Forest
        self.classifier = self.pipeline.named_steps[
            "classifier"
        ]

        # Retrieve transformed feature names
        self.feature_names = (
            self.preprocessor.get_feature_names_out()
        )

        # Identify mortality class index
        self.class_index = list(
            self.classifier.classes_
        ).index(1)

        # Initialise SHAP TreeExplainer
        self.explainer = shap.TreeExplainer(
            self.classifier,
            feature_perturbation="tree_path_dependent",
            model_output="raw"
        )

    def explain(self, features: dict):

        # Check required features
        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in features
        ]

        if missing_columns:

            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        # Convert input into DataFrame
        data = pd.DataFrame(
            [
                {
                    col: features[col]
                    for col in FEATURE_COLUMNS
                }
            ]
        )

        # Apply same numerical conversion as prediction
        for col in FEATURE_COLUMNS:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        # Apply fitted preprocessing
        transformed_data = self.preprocessor.transform(
            data
        )

        # Calculate SHAP explanation
        explanation = self.explainer(
            transformed_data
        )

        # Extract SHAP values for mortality class
        shap_values = np.asarray(
            explanation.values
        )

        base_values = np.asarray(
            explanation.base_values
        )

        # Expected shape:
        # (samples, features, classes)
        if shap_values.ndim != 3:

            raise ValueError(
                f"Unexpected SHAP shape: "
                f"{shap_values.shape}"
            )

        mortality_shap_values = shap_values[
            0, :, self.class_index
        ]

        base_probability = float(
            base_values[0, self.class_index]
        )

        # Calculate actual model probability
        probability = float(
            self.pipeline.predict_proba(data)[
                0, self.class_index
            ]
        )

        # Reconstruct probability using SHAP
        reconstructed_probability = float(
            base_probability
            + mortality_shap_values.sum()
        )

        # Validate SHAP additivity
        additivity_error = abs(
            probability - reconstructed_probability
        )

        additivity_passed = bool(
            np.isclose(
                probability,
                reconstructed_probability,
                atol=1e-6,
                rtol=0
            )
        )

        if not additivity_passed:

            raise ValueError(
                f"SHAP additivity check failed. "
                f"Error: {additivity_error}"
            )

        # Store all 22 transformed contributions
        detailed_contributions = []

        # Prepare 11 grouped clinical contributions
        grouped_values = {
            feature: {
                "value_contribution": 0.0,
                "missing_indicator_contribution": 0.0
            }
            for feature in FEATURE_COLUMNS
        }

        for name, value in zip(
            self.feature_names,
            mortality_shap_values
        ):

            value = float(value)

            clean_name = str(name).removeprefix(
                "numeric__"
            )

            is_missing_indicator = (
                clean_name.startswith(
                    "missingindicator_"
                )
            )

            if is_missing_indicator:

                original_feature = (
                    clean_name.removeprefix(
                        "missingindicator_"
                    )
                )

                grouped_values[original_feature][
                    "missing_indicator_contribution"
                ] += value

            else:

                original_feature = clean_name

                grouped_values[original_feature][
                    "value_contribution"
                ] += value

            detailed_contributions.append(
                {
                    "transformed_feature": str(name),
                    "original_feature": original_feature,
                    "is_missing_indicator":
                        is_missing_indicator,
                    "shap_value": value,
                    "contribution_percentage_points":
                        round(value * 100, 4)
                }
            )

        # Generate grouped clinical explanations
        grouped_contributions = []

        for feature, contributions in (
            grouped_values.items()
        ):

            value_contribution = contributions[
                "value_contribution"
            ]

            missing_contribution = contributions[
                "missing_indicator_contribution"
            ]

            total_contribution = (
                value_contribution
                + missing_contribution
            )

            original_value = data.iloc[0][feature]

            is_missing = bool(
                pd.isna(original_value)
            )

            if total_contribution > 1e-10:

                direction = "increases_prediction"

            elif total_contribution < -1e-10:

                direction = "decreases_prediction"

            else:

                direction = "neutral"

            grouped_contributions.append(
                {
                    "feature": feature,

                    "original_value": (
                        None if is_missing
                        else float(original_value)
                    ),

                    "is_missing": is_missing,

                    "value_contribution":
                        value_contribution,

                    "missing_indicator_contribution":
                        missing_contribution,

                    "shap_value":
                        total_contribution,

                    "contribution_percentage_points":
                        round(
                            total_contribution * 100,
                            4
                        ),

                    "direction": direction
                }
            )

        # Sort by absolute contribution
        grouped_contributions.sort(
            key=lambda item: abs(
                item["shap_value"]
            ),
            reverse=True
        )

        detailed_contributions.sort(
            key=lambda item: abs(
                item["shap_value"]
            ),
            reverse=True
        )

        # Identify strongest positive contributions
        top_increasing_features = [
            item
            for item in grouped_contributions
            if item["direction"]
            == "increases_prediction"
        ][:5]

        # Identify strongest negative contributions
        top_decreasing_features = [
            item
            for item in grouped_contributions
            if item["direction"]
            == "decreases_prediction"
        ][:5]

        return {
            "model_version": "v3_random_forest",

            "explanation_method": "SHAP TreeExplainer",

            "explained_class": 1,

            "base_probability": base_probability,

            "base_percentage": round(
                base_probability * 100, 2
            ),

            "mortality_probability": probability,

            "mortality_percentage": round(
                probability * 100, 2
            ),

            "reconstructed_probability":
                reconstructed_probability,

            "additivity_error": additivity_error,

            "additivity_passed": additivity_passed,

            "original_feature_count":
                len(FEATURE_COLUMNS),

            "transformed_feature_count":
                len(self.feature_names),

            "grouped_contributions":
                grouped_contributions,

            "detailed_contributions":
                detailed_contributions,

            "top_increasing_features":
                top_increasing_features,

            "top_decreasing_features":
                top_decreasing_features,

            "limitations": [
                "SHAP explains model behaviour, not causality.",
                "Feature contributions depend on the trained model.",
                "Missingness may reflect measurement practices.",
                "Not validated for clinical decision-making."
            ]
        }


# Cache the explanation engine
@lru_cache(maxsize=1)
def get_explainer():

    return MortalityExplainer()


# Public explanation function
def explain_mortality_v3(features: dict):

    explainer = get_explainer()

    return explainer.explain(features)
