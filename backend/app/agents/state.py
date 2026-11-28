
from typing import TypedDict, Any


class MortalityAgentState(TypedDict, total=False):

    # Patient identification
    stay_id: int
    subject_id: int

    # Data Agent
    features: dict[str, Any]

    # Clinical Agent
    clinical_summary: dict[str, Any]

    # ML Agent
    prediction: dict[str, Any]

    # Reasoning Agent
    reasoning_summary: dict[str, Any]

    # Report Agent
    final_report: dict[str, Any]

    # Error handling
    error: str
