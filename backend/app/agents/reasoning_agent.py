from app.agents.state import MortalityAgentState


def reasoning_agent(state: MortalityAgentState):

    print("\nREASONING AGENT STARTED")

    prediction = state.get("prediction")
    clinical_summary = state.get("clinical_summary")

    # Validate input from previous agents
    if not prediction or not clinical_summary:
        return {
            "error": "Prediction or clinical analysis is missing."
        }

    # Extract ML prediction
    probability = prediction["mortality_probability"]
    threshold = prediction["threshold"]
    predicted_class = prediction["predicted_class"]

    # Extract clinical analysis
    abnormal_count = clinical_summary["abnormal_count"]
    missing_count = clinical_summary["missing_count"]

    abnormal_features = clinical_summary[
        "abnormal_features"
    ]

    missing_features = clinical_summary[
        "missing_features"
    ]

    # Interpret model classification
    if probability >= threshold:
        risk_status = "above_threshold"
    else:
        risk_status = "below_threshold"

    # Interpret clinical findings
    if abnormal_count > 0:
        clinical_status = "abnormalities_detected"
    else:
        clinical_status = "no_abnormalities_detected"

    # Generate evidence
    evidence = []

    for feature in abnormal_features:

        feature_name = feature["feature"]
        value = feature["value"]
        status = feature["status"]

        evidence.append(
            f"{feature_name}: {value} ({status})"
        )

    # Generate interpretation
    interpretation = (
        f"The estimated in-hospital mortality "
        f"probability is {probability * 100:.2f}%. "
        f"The prediction is {'above' if probability >= threshold else 'below'} "
        f"the classification threshold of "
        f"{threshold * 100:.2f}%. "
        f"Clinical analysis identified "
        f"{abnormal_count} measurements outside "
        f"the selected reference ranges."
    )

    # Add contextual warning
    if predicted_class == 0 and abnormal_count > 0:

        interpretation += (
            " A below-threshold prediction does not "
            "indicate an absence of clinical abnormalities."
        )

    # Handle missing clinical information
    if missing_count > 0:

        interpretation += (
            f" There are {missing_count} missing clinical "
            f"measurements, limiting clinical interpretation."
        )

    # Generate limitations
    limitations = [
        "Prediction is based on first 24-hour ICU features.",
        "Clinical reference ranges are simplified.",
        "Clinical abnormalities do not establish a diagnosis.",
        "The model is not validated for clinical deployment.",
        "The prediction does not guarantee patient survival."
    ]

    reasoning_summary = {
        "mortality_probability": probability,
        "mortality_percentage": round(probability * 100, 2),
        "predicted_class": predicted_class,
        "threshold": threshold,
        "risk_status": risk_status,
        "clinical_status": clinical_status,
        "abnormal_count": abnormal_count,
        "missing_count": missing_count,
        "missing_features": missing_features,
        "supporting_evidence": evidence,
        "interpretation": interpretation,
        "limitations": limitations,
    }

    print("Reasoning analysis completed")

    return {
        "reasoning_summary": reasoning_summary
    }