
from langgraph.graph import StateGraph, START, END

from app.agents.state import MortalityAgentState

from app.agents.supervisor_agent import supervisor_agent
from app.agents.data_agent import data_agent
from app.agents.manual_input_agent import manual_input_agent
from app.agents.clinical_agent import clinical_agent
from app.agents.ml_agent import ml_agent
from app.agents.explainability_agent import explainability_agent
from app.agents.reasoning_agent import reasoning_agent
from app.agents.report_agent import report_agent


# Supervisor routing
def route_supervisor(state: MortalityAgentState):

    if state.get("error"):
        return "end"

    return state.get(
        "supervisor_decision",
        "end"
    )


# Check whether an agent failed
def check_agent_status(state: MortalityAgentState):

    if state.get("error"):
        return "end"

    return "continue"


def build_mortality_graph():

    workflow = StateGraph(MortalityAgentState)

    # Register all eight agents

    workflow.add_node(
        "supervisor_agent",
        supervisor_agent
    )

    workflow.add_node(
        "data_agent",
        data_agent
    )

    workflow.add_node(
        "manual_input_agent",
        manual_input_agent
    )

    workflow.add_node(
        "clinical_agent",
        clinical_agent
    )

    workflow.add_node(
        "ml_agent",
        ml_agent
    )

    workflow.add_node(
        "explainability_agent",
        explainability_agent
    )

    workflow.add_node(
        "reasoning_agent",
        reasoning_agent
    )

    workflow.add_node(
        "report_agent",
        report_agent
    )

    # Start workflow
    workflow.add_edge(
        START,
        "supervisor_agent"
    )

    # Supervisor routing
    workflow.add_conditional_edges(
        "supervisor_agent",
        route_supervisor,
        {
            "data_agent": "data_agent",
            "manual_input_agent": "manual_input_agent",
            "end": END
        }
    )

    # Data Agent -> Clinical Agent
    workflow.add_conditional_edges(
        "data_agent",
        check_agent_status,
        {
            "continue": "clinical_agent",
            "end": END
        }
    )

    # Manual Input Agent -> Clinical Agent
    workflow.add_conditional_edges(
        "manual_input_agent",
        check_agent_status,
        {
            "continue": "clinical_agent",
            "end": END
        }
    )

    # Clinical Agent -> ML Agent
    workflow.add_conditional_edges(
        "clinical_agent",
        check_agent_status,
        {
            "continue": "ml_agent",
            "end": END
        }
    )

    # ML Agent -> Explainability Agent
    workflow.add_conditional_edges(
        "ml_agent",
        check_agent_status,
        {
            "continue": "explainability_agent",
            "end": END
        }
    )

    # Explainability Agent -> Reasoning Agent
    workflow.add_conditional_edges(
        "explainability_agent",
        check_agent_status,
        {
            "continue": "reasoning_agent",
            "end": END
        }
    )

    # Reasoning Agent -> Report Agent
    workflow.add_conditional_edges(
        "reasoning_agent",
        check_agent_status,
        {
            "continue": "report_agent",
            "end": END
        }
    )

    # Finish workflow
    workflow.add_edge(
        "report_agent",
        END
    )

    return workflow.compile()


mortality_graph = build_mortality_graph()
