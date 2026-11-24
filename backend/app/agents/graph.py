
from langgraph.graph import StateGraph, START, END

from app.agents.state import MortalityAgentState
from app.agents.data_agent import data_agent
from app.agents.ml_agent import ml_agent


def route_after_data(state: MortalityAgentState):

    if state.get("error"):
        return "stop"

    if not state.get("features"):
        return "stop"

    return "predict"


def build_graph():

    workflow = StateGraph(MortalityAgentState)

    # Register agent nodes
    workflow.add_node("data_agent", data_agent)
    workflow.add_node("ml_agent", ml_agent)

    # Start with Data Agent
    workflow.add_edge(START, "data_agent")

    # Conditional routing
    workflow.add_conditional_edges(
        "data_agent",
        route_after_data,
        {
            "predict": "ml_agent",
            "stop": END,
        },
    )

    # End after ML prediction
    workflow.add_edge("ml_agent", END)

    # Compile the workflow
    return workflow.compile()


mortality_graph = build_graph()
