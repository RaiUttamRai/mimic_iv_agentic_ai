
from app.agents.state import MortalityAgentState
from app.ml.predict_v3 import MortalityPredictor


predictor = MortalityPredictor()


def ml_agent(state: MortalityAgentState):

    if state.get("error"):
        return {}

    features = state.get("features")

    if not features:
        return {
            "error": "Clinical features not available"
        }

    prediction = predictor.predict(features)

    return {
        "prediction": prediction
    }
