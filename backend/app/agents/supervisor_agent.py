
from app.agents.state import MortalityAgentState


def supervisor_agent(state: MortalityAgentState):

    print("\nSUPERVISOR AGENT STARTED")

    # Retrieve user inputs
    input_mode = state.get("input_mode")
    stay_id = state.get("stay_id")
    manual_features = state.get("manual_features")

    # Reject unsupported prediction modes
    if input_mode not in (None, "database", "manual"):
        return {
            "error": "Unsupported input mode.",
            "supervisor_decision": "end"
        }

    # Reject ambiguous inputs
    if stay_id is not None and manual_features is not None:
        return {
            "error": (
                "Provide either stay_id or manual_features, "
                "not both."
            ),
            "supervisor_decision": "end"
        }

    # Automatically determine input mode
    if input_mode is None:

        if stay_id is not None:
            input_mode = "database"

        elif manual_features is not None:
            input_mode = "manual"

        else:
            return {
                "error": "No valid input was provided.",
                "supervisor_decision": "end"
            }

    # Database prediction
    if input_mode == "database":

        if (
            isinstance(stay_id, bool)
            or not isinstance(stay_id, int)
            or stay_id <= 0
        ):
            return {
                "error": "A valid stay_id is required.",
                "supervisor_decision": "end"
            }

        print("Selected mode: DATABASE")
        print("Routing to Data Agent")

        return {
            "input_mode": "database",
            "supervisor_decision": "data_agent"
        }

    # Manual prediction
    if input_mode == "manual":

        if (
            not isinstance(manual_features, dict)
            or not manual_features
        ):
            return {
                "error": "Manual clinical features are required.",
                "supervisor_decision": "end"
            }

        print("Selected mode: MANUAL")
        print("Routing to Manual Input Agent")

        return {
            "input_mode": "manual",
            "supervisor_decision": "manual_input_agent"
        }

    return {
        "error": "Unable to determine prediction mode.",
        "supervisor_decision": "end"
    }
