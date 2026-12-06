
import math

from app.agents.state import MortalityAgentState

from app.ml.explain_v3 import explain_mortality_v3


def explainability_agent(state: MortalityAgentState):

    print("\nEXPLAINABILITY AGENT STARTED")

    # 1. Check previous agent errors
    if state.get("error"):

        return {
            "error": state["error"]
        }

    # 2. Retrieve shared state
    features = state.get("features")

    prediction = state.get("prediction")

    # 3. Validate required information
    if not isinstance(features, dict) or not features:

        return {
            "error": "Clinical features are missing."
        }

    if not isinstance(prediction, dict) or not prediction:

        return {
            "error": "Mortality prediction is missing."
        }

    try:

        # 4. Generate SHAP explanation
        explanation = explain_mortality_v3(
            features
        )

        # 5. Validate model version
        if (
            prediction["model_version"]
            != explanation["model_version"]
        ):

            return {
                "error": "Prediction and explanation model versions do not match."
            }

        # 6. Validate SHAP additivity
        if not explanation["additivity_passed"]:

            return {
                "error": "SHAP additivity validation failed."
            }

        # 7. Retrieve prediction probabilities
        model_probability = float(
            prediction["mortality_probability"]
        )

        shap_probability = float(
            explanation["mortality_probability"]
        )

        # 8. Validate prediction consistency
        consistency_passed = math.isclose(
            model_probability,
            shap_probability,
            abs_tol=0.000050001,
            rel_tol=0
        )

        if not consistency_passed:

            return {
                "error": "ML prediction and SHAP probability do not match."
            }

        # 9. Retrieve grouped contributions
        grouped_contributions = explanation[
            "grouped_contributions"
        ]

        top_increasing = explanation[
            "top_increasing_features"
        ]

        top_decreasing = explanation[
            "top_decreasing_features"
        ]

        # 10. Identify strongest overall contributor
        strongest_feature = max(
            grouped_contributions,
            key=lambda item: abs(
                item["shap_value"]
            )
        )

        # 11. Calculate net SHAP contribution
        net_contribution = sum(
            item["shap_value"]
            for item in grouped_contributions
        )

        # 12. Generate readable explanation
        interpretation = (
            f"The SHAP baseline mortality probability is "
            f"{explanation['base_percentage']:.2f}%. "
            f"The model predicts an in-hospital mortality "
            f"probability of "
            f"{explanation['mortality_percentage']:.2f}%. "
            f"The combined feature contribution is "
            f"{net_contribution * 100:+.2f} percentage points."
        )

        if top_increasing:

            strongest_increasing = top_increasing[0]

            interpretation += (
                f" The strongest positive contribution "
                f"was {strongest_increasing['feature']}, "
                f"with "
                f"{strongest_increasing['contribution_percentage_points']:+.2f} "
                f"percentage points."
            )

        if top_decreasing:

            strongest_decreasing = top_decreasing[0]

            interpretation += (
                f" The strongest negative contribution "
                f"was {strongest_decreasing['feature']}, "
                f"with "
                f"{strongest_decreasing['contribution_percentage_points']:+.2f} "
                f"percentage points."
            )

        # 13. Prepare explanation summary
        explanation_summary = {

            "model_version":
                explanation["model_version"],

            "explanation_method":
                explanation["explanation_method"],

            "explained_class":
                explanation["explained_class"],

            "base_probability":
                explanation["base_probability"],

            "base_percentage":
                explanation["base_percentage"],

            "mortality_probability":
                shap_probability,

            "mortality_percentage":
                explanation["mortality_percentage"],

            "reconstructed_probability":
                explanation["reconstructed_probability"],

            "additivity_error":
                explanation["additivity_error"],

            "additivity_passed":
                explanation["additivity_passed"],

            "prediction_consistency_passed":
                consistency_passed,

            "original_feature_count":
                explanation["original_feature_count"],

            "transformed_feature_count":
                explanation["transformed_feature_count"],

            "net_contribution_percentage_points":
                round(net_contribution * 100, 4),

            "strongest_feature":
                strongest_feature,

            "top_increasing_features":
                top_increasing,

            "top_decreasing_features":
                top_decreasing,

            "grouped_contributions":
                grouped_contributions,

            "detailed_contributions":
                explanation["detailed_contributions"],

            "interpretation":
                interpretation,

            "limitations":
                explanation["limitations"]
        }

        print(
            "SHAP explanation generated successfully"
        )

        print(
            "Prediction consistency:",
            consistency_passed
        )

        print(
            "SHAP additivity:",
            explanation["additivity_passed"]
        )

        print(
            "Baseline mortality:",
            explanation["base_percentage"],
            "%"
        )

        print(
            "Predicted mortality:",
            explanation["mortality_percentage"],
            "%"
        )

        print(
            "Strongest contributing feature:",
            strongest_feature["feature"]
        )

        print("Explainability Agent completed")

        # 14. Return updated LangGraph state
        return {
            "explanation_summary": explanation_summary
        }

    except (ValueError, KeyError, TypeError, RuntimeError) as error:

        return {
            "error": (
                f"Explainability Agent failed: {error}"
            )
        }
