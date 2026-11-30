
from app.agents.state import MortalityAgentState

from app.ml.predict_manual_v3 import validate_features


def manual_input_agent(state: MortalityAgentState):

    print("\nMANUAL INPUT AGENT STARTED")

    if state.get("error"):
        return {"error": state["error"]}

    manual_features = state.get("manual_features")

    if not isinstance(manual_features, dict):
        return {
            "error": "Manual features must be a dictionary."
        }

    try:

        validated_features = validate_features(
            manual_features
        )

    except ValueError as error:

        return {
            "error": str(error)
        }

    print("Manual clinical features validated")
    print("Manual Input Agent completed")

    return {
        "features": validated_features
    }
