
from langgraph.graph import StateGraph, START, END

from app.agents.state import MortalityAgentState
from app.agents.data_agent import data_agent
from app.agents.clinical_agent import clinical_agent
from app.agents.ml_agent import ml_agent
from app.agents.reasoning_agent import reasoning_agent
from app.agents.report_agent import report_agent


def build_mortality_graph():

    # Create workflow
    workflow = StateGraph(MortalityAgentState)

    # Register all agents
    workflow.add_node("data_agent", data_agent)

    workflow.add_node("clinical_agent", clinical_agent)

    workflow.add_node("ml_agent", ml_agent)

    workflow.add_node("reasoning_agent", reasoning_agent)

    workflow.add_node("report_agent", report_agent)

    # Define workflow connections
    workflow.add_edge(START, "data_agent")

    workflow.add_edge(
        "data_agent",
        "clinical_agent"
    )

    workflow.add_edge(
        "clinical_agent",
        "ml_agent"
    )

    workflow.add_edge(
        "ml_agent",
        "reasoning_agent"
    )

    workflow.add_edge(
        "reasoning_agent",
        "report_agent"
    )

    workflow.add_edge(
        "report_agent",
        END
    )

    # Compile workflow
    return workflow.compile()


# Create executable graph
mortality_graph = build_mortality_graph()
