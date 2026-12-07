
from datetime import datetime, timezone

from app.agents.state import MortalityAgentState


def report_agent(state: MortalityAgentState):

    print("\nREPORT AGENT STARTED")

    # Check previous agent errors
    if state.get("error"):
        return {
            "error": state["error"]
        }

    # Retrieve previous agent outputs
    features = state.get("features")

    prediction = state.get("prediction")

    clinical_summary = state.get(
        "clinical_summary"
    )

    explanation = state.get(
        "explanation_summary"
    )

    reasoning_summary = state.get(
        "reasoning_summary"
    )

    # Validate required outputs
    if not all([
        features,
        prediction,
        clinical_summary,
        explanation,
        reasoning_summary
    ]):
        return {
            "error": "Required agent outputs are missing."
        }

    # Generate final report
    final_report = {

        "report_title":
            "Explainable ICU Mortality Assessment Report",

        "generated_at":
            datetime.now(timezone.utc).isoformat(),

        "input_mode":
            state.get("input_mode"),

        "patient_information": {

            "stay_id":
                state.get("stay_id"),

            "subject_id":
                state.get("subject_id")
        },

        "model_information": {

            "model_version":
                prediction["model_version"],

            "observation_window_hours":
                24,

            "prediction_target":
                "In-hospital mortality",

            "explanation_method":
                explanation["explanation_method"]
        },

        "clinical_features":
            features,

        "clinical_assessment": {

            "total_features_checked":
                clinical_summary["total_features_checked"],

            "abnormal_count":
                clinical_summary["abnormal_count"],

            "missing_count":
                clinical_summary["missing_count"],

            "abnormal_features":
                clinical_summary["abnormal_features"],

            "missing_features":
                clinical_summary["missing_features"],

            "findings":
                clinical_summary["findings"]
        },

        "mortality_assessment": {

            "mortality_probability":
                prediction["mortality_probability"],

            "mortality_percentage":
                prediction["mortality_percentage"],

            "predicted_class":
                prediction["predicted_class"],

            "threshold":
                prediction["threshold"],

            "risk_status":
                reasoning_summary["risk_status"]
        },

        "explainability": {

            "method":
                explanation["explanation_method"],

            "baseline_probability":
                explanation["base_probability"],

            "baseline_percentage":
                explanation["base_percentage"],

            "mortality_probability":
                explanation["mortality_probability"],

            "reconstructed_probability":
                explanation["reconstructed_probability"],

            "net_contribution_percentage_points":
                explanation[
                    "net_contribution_percentage_points"
                ],

            "strongest_feature":
                explanation["strongest_feature"],

            "top_increasing_features":
                explanation["top_increasing_features"],

            "top_decreasing_features":
                explanation["top_decreasing_features"],

            "grouped_contributions":
                explanation["grouped_contributions"],

            "detailed_contributions":
                explanation["detailed_contributions"],

            "original_feature_count":
                explanation["original_feature_count"],

            "transformed_feature_count":
                explanation["transformed_feature_count"],

            "additivity_error":
                explanation["additivity_error"],

            "additivity_passed":
                explanation["additivity_passed"],

            "prediction_consistency_passed":
                explanation[
                    "prediction_consistency_passed"
                ],

            "interpretation":
                explanation["interpretation"],

            "limitations":
                explanation["limitations"]
        },

        "reasoning": {

            "clinical_status":
                reasoning_summary["clinical_status"],

            "supporting_evidence":
                reasoning_summary["supporting_evidence"],

            "shap_evidence":
                reasoning_summary["shap_evidence"],

            "interpretation":
                reasoning_summary["interpretation"]
        },

        "limitations":
            reasoning_summary["limitations"],

        "disclaimer": (
            "This report is generated for academic "
            "and research purposes only. "
            "It is not validated for clinical "
            "decision-making."
        )
    }

    print("Clinical assessment included")
    print("Mortality prediction included")
    print("SHAP explanation included")
    print("Reasoning summary included")
    print("Report generation completed")

    return {
        "final_report": final_report
    }
