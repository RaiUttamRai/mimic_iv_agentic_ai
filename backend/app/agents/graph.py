from langgraph.graph import StateGraph, START, END

from app.agents.state import MortalityAgentState
from app.agents.data_agent import data_agent
from app.agents.clinical_agent import clinical_agent
from app.agents.ml_agent import ml_agent


def route_after_data(state: MortalityAgentState):

    if state.get("error"):
        return "end"

    return "clinical_agent"


def route_after_clinical(state: MortalityAgentState):

    if state.get("error"):
        return "end"

    return "ml_agent"


# Create workflow
workflow = StateGraph(MortalityAgentState)


# Register agents
workflow.add_node("data_agent", data_agent)

workflow.add_node("clinical_agent", clinical_agent)

workflow.add_node("ml_agent", ml_agent)


# Define starting point
workflow.add_edge(START, "data_agent")


# Route after Data Agent
workflow.add_conditional_edges(
    "data_agent",
    route_after_data,
    {
        "clinical_agent": "clinical_agent",
        "end": END,
    },
)


# Route after Clinical Agent
workflow.add_conditional_edges(
    "clinical_agent",
    route_after_clinical,
    {
        "ml_agent": "ml_agent",
        "end": END,
    },
)


# Define ending point
workflow.add_edge("ml_agent", END)


# Compile workflow
mortality_graph = workflow.compile()