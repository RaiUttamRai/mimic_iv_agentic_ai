
from typing import TypedDict, Any


class MortalityAgentState(TypedDict, total=False):
    stay_id: int
    subject_id: int
    features: dict[str, Any]
    prediction: dict[str, Any]
    clinical_summary: dict[str, Any]
    reasoning_summary: dict[str, Any]
    error: str
    
