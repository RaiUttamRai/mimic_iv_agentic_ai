"""Private in-memory LangGraph channels; caller supplies no internal state."""
from typing import Any
from typing_extensions import TypedDict

from .schemas import EvidencePacket
from .generation_schema import NeuralDraft
from .neural_agent import NeuralGenerationAgent
from .correction_agent import CorrectionAttempt


class NeuroSymbolicInput(TypedDict):
    request: dict[str, Any]


class NeuroSymbolicOutput(TypedDict, total=False):
    status: str
    stop_reason: str
    packet: EvidencePacket
    initial_draft: NeuralDraft
    attempts: tuple[CorrectionAttempt, ...]
    report_canonical: str
    trace: tuple[str, ...]
    stage_seconds: dict[str, float]


class NeuroSymbolicState(NeuroSymbolicInput, NeuroSymbolicOutput, total=False):
    session: NeuralGenerationAgent
