
from datetime import datetime, timezone

from app.agents.state import MortalityAgentState


def report_agent(state: MortalityAgentState):

    print("\nREPORT AGENT STARTED")

    # Check previous agent errors
    if state.get("error"):
        return {"error": state["error"]}

    # Retrieve outputs from previous agents
    features = state.get("features")
    prediction = state.get("prediction")
    clinical_summary = state.get("clinical_summary")
    reasoning_summary = state.get("reasoning_summary")

    # Validate required information
    if not all([
        features,
        prediction,
        clinical_summary,
        reasoning_summary
    ]):
        return {
            "error": "Required agent outputs are missing."
        }

    # Generate structured report
    final_report = {

        "report_title": "ICU Mortality Assessment Report",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "patient_information": {
            "stay_id": state.get("stay_id"),
            "subject_id": state.get("subject_id"),
        },

        "model_information": {
            "model_version": prediction["model_version"],
            "observation_window_hours": 24,
            "prediction_target": "In-hospital mortality",
        },

        "clinical_features": features,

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
                clinical_summary["findings"],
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
                reasoning_summary["risk_status"],
        },

        "reasoning": {
            "clinical_status":
                reasoning_summary["clinical_status"],

            "supporting_evidence":
                reasoning_summary["supporting_evidence"],

            "interpretation":
                reasoning_summary["interpretation"],
        },

        "limitations": reasoning_summary["limitations"],

        "disclaimer": (
            "This report is generated for academic "
            "and research purposes only. It is not "
            "validated for clinical decision-making."
        ),
    }

    print("Report generation completed")

    return {
        "final_report": final_report
    }
