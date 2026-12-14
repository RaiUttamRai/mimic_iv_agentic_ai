from typing import Any, Literal
from typing_extensions import TypedDict

WorkflowStatus = Literal["complete", "partial", "rejected", "failed"]


class MortalityGraphInputV31(TypedDict):
    # Only a request enters the internal compiled graph, never an existing state.
    request: dict[str, Any]


class MortalityGraphOutputV31(TypedDict, total=False):
    workflow_status: WorkflowStatus
    input_mode: Literal["manual", "database"]
    trace: list[str]
    error_code: str
    error: str
    rejection_details: dict[str, Any]
    final_report: dict[str, Any]


class MortalityAgentStateV31(MortalityGraphInputV31, MortalityGraphOutputV31, total=False):
    supervisor_decision: Literal["data_agent", "manual_input_agent", "end"]
    stay_id: int | None
    subject_id: int | None
    raw_features: dict[str, Any]
    features: dict[str, float | None]
    data_quality: dict[str, Any]
    prediction: dict[str, Any]
    assessment_v3_1: dict[str, Any]
    reasoning_summary: dict[str, Any]
