from typing import TypedDict, Any, Literal


class MortalityAgentState(TypedDict, total=False):

    input_mode: Literal["database", "manual"]

    stay_id: int
    subject_id: int

    manual_features: dict[str, Any]

    supervisor_decision: str

    features: dict[str, Any]

    clinical_summary: dict[str, Any]

    prediction: dict[str, Any]

    explanation_summary: dict[str, Any]

    reasoning_summary: dict[str, Any]

    final_report: dict[str, Any]

    error: str