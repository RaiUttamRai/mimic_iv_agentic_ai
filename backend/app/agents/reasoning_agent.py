
from app.agents.state import MortalityAgentState


def reasoning_agent(state: MortalityAgentState):

    print("\nREASONING AGENT STARTED")

    # Check previous errors
    if state.get("error"):

        return {
            "error": state["error"]
        }

    # Retrieve previous agent outputs
    prediction = state.get("prediction")

    clinical_summary = state.get(
        "clinical_summary"
    )

    explanation = state.get(
        "explanation_summary"
    )

    # Validate required outputs
    if not prediction or not clinical_summary:

        return {
            "error": "Prediction or clinical analysis is missing."
        }

    if not explanation:

        return {
            "error": "SHAP explanation is missing."
        }

    if not explanation.get("additivity_passed"):

        return {
            "error": "SHAP validation failed."
        }

    if not explanation.get(
        "prediction_consistency_passed"
    ):

        return {
            "error": "Prediction consistency validation failed."
        }

    # Use full-precision SHAP-validated probability
    probability = explanation[
        "mortality_probability"
    ]

    threshold = prediction["threshold"]

    predicted_class = prediction[
        "predicted_class"
    ]

    # Verify classification consistency
    if predicted_class != int(
        probability >= threshold
    ):

        return {
            "error": "Prediction class and threshold are inconsistent."
        }

    # Clinical information
    abnormal_count = clinical_summary[
        "abnormal_count"
    ]

    missing_count = clinical_summary[
        "missing_count"
    ]

    abnormal_features = clinical_summary[
        "abnormal_features"
    ]

    missing_features = clinical_summary[
        "missing_features"
    ]

    # SHAP information
    top_increasing = explanation[
        "top_increasing_features"
    ]

    top_decreasing = explanation[
        "top_decreasing_features"
    ]

    strongest_feature = explanation[
        "strongest_feature"
    ]

    baseline = explanation[
        "base_probability"
    ]

    # Risk classification
    risk_status = (
        "above_threshold"
        if predicted_class == 1
        else "below_threshold"
    )

    clinical_status = (
        "abnormalities_detected"
        if abnormal_count > 0
        else "no_abnormalities_detected"
    )

    # Clinical supporting evidence
    clinical_evidence = [

        f"{item['feature']}: "
        f"{item['value']} "
        f"({item['status']})"

        for item in abnormal_features
    ]

    # SHAP supporting evidence
    shap_evidence = []

    for item in top_increasing[:3]:

        shap_evidence.append(
            f"{item['feature']} increased "
            f"the model prediction by "
            f"{item['contribution_percentage_points']:.2f} "
            f"percentage points."
        )

    for item in top_decreasing[:3]:

        shap_evidence.append(
            f"{item['feature']} decreased "
            f"the model prediction by "
            f"{abs(item['contribution_percentage_points']):.2f} "
            f"percentage points."
        )

    # Generate combined interpretation
    interpretation = (

        f"The estimated in-hospital mortality "
        f"probability is {probability * 100:.2f}%. "

        f"The prediction is "
        f"{'above' if predicted_class == 1 else 'below'} "
        f"the classification threshold of "
        f"{threshold * 100:.2f}%. "

        f"Clinical analysis identified "
        f"{abnormal_count} measurements outside "
        f"the selected reference ranges. "

        f"The SHAP baseline is "
        f"{baseline * 100:.2f}%. "

        f"The strongest grouped model contribution "
        f"was {strongest_feature['feature']}, "
        f"with "
        f"{strongest_feature['contribution_percentage_points']:+.2f} "
        f"percentage points."
    )

    if predicted_class == 0 and abnormal_count > 0:

        interpretation += (
            " A below-threshold prediction does "
            "not indicate an absence of clinical "
            "abnormalities."
        )

    if missing_count > 0:

        interpretation += (
            f" There are {missing_count} missing "
            f"clinical measurements, limiting "
            f"clinical interpretation."
        )

    interpretation += (
        " SHAP contributions describe model "
        "behaviour and do not establish causality."
    )

    # Limitations
    limitations = [

        "Prediction is based on first 24-hour ICU features.",

        "Clinical reference ranges are simplified.",

        "Clinical abnormalities do not establish a diagnosis.",

        "SHAP contributions explain model behaviour, not causality.",

        "Missing measurements may reflect measurement practices.",

        "The model is not validated for clinical deployment.",

        "The prediction does not guarantee patient survival."
    ]

    # Prepare reasoning output
    reasoning_summary = {

        "mortality_probability":
            probability,

        "mortality_percentage":
            round(probability * 100, 2),

        "predicted_class":
            predicted_class,

        "threshold":
            threshold,

        "risk_status":
            risk_status,

        "clinical_status":
            clinical_status,

        "abnormal_count":
            abnormal_count,

        "missing_count":
            missing_count,

        "missing_features":
            missing_features,

        "supporting_evidence":
            clinical_evidence,

        "shap_evidence":
            shap_evidence,

        "shap_baseline_probability":
            baseline,

        "strongest_contributing_feature":
            strongest_feature,

        "top_increasing_features":
            top_increasing,

        "top_decreasing_features":
            top_decreasing,

        "interpretation":
            interpretation,

        "limitations":
            limitations
    }

    print("Clinical evidence analysed")

    print("SHAP evidence analysed")

    print("Reasoning analysis completed")

    return {
        "reasoning_summary": reasoning_summary
    }
