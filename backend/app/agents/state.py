from typing import TypedDict, Any, Literal


class MortalityAgentState(TypedDict, total=False):

    # Input mode
    input_mode: Literal["database", "manual"]

    # Patient identification
    stay_id: int
    subject_id: int

    # Manual input
    manual_features: dict[str, Any]

    # Supervisor output
    supervisor_decision: str

    # Data Agent output
    features: dict[str, Any]

    # Clinical Agent output
    clinical_summary: dict[str, Any]

    # ML Agent output
    prediction: dict[str, Any]

    # Reasoning Agent output
    reasoning_summary: dict[str, Any]

    # Report Agent output
    final_report: dict[str, Any]

    # Error handling
    error: str