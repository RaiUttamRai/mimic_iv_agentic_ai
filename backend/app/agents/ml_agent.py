
from functools import lru_cache

from app.agents.state import MortalityAgentState
from app.ml.predict_v3 import MortalityPredictor


# Load the predictor only once
@lru_cache(maxsize=1)
def get_predictor():

    return MortalityPredictor()


def ml_agent(state: MortalityAgentState):

    print("\nML AGENT STARTED")

    # Check previous agent errors
    if state.get("error"):
        return {
            "error": state["error"]
        }

    # Identify prediction mode
    input_mode = state.get(
        "input_mode", "database"
    )

    # Validate prediction mode
    if input_mode not in ("database", "manual"):

        return {
            "error": "Unsupported prediction mode."
        }

    # Retrieve clinical features from shared state
    features = state.get("features")

    if not isinstance(features, dict) or not features:

        return {
            "error": "Clinical features are missing."
        }

    try:

        print(
            f"Prediction mode: {input_mode.upper()}"
        )

        # Load existing trained predictor
        predictor = get_predictor()

        # Generate mortality prediction
        prediction = predictor.predict(features)

        print("Mortality prediction completed")

        print(
            f"Mortality probability: "
            f"{prediction['mortality_percentage']}%"
        )

        print(
            f"Predicted class: "
            f"{prediction['predicted_class']}"
        )

        return {
            "prediction": prediction
        }

    except Exception as error:

        return {
            "error": f"ML Agent failed: {str(error)}"
        }
