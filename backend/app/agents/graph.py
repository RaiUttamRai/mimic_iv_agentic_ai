
from langgraph.graph import StateGraph, START, END

from app.agents.state import MortalityAgentState

from app.agents.supervisor_agent import supervisor_agent
from app.agents.data_agent import data_agent
from app.agents.manual_input_agent import manual_input_agent
from app.agents.clinical_agent import clinical_agent
from app.agents.ml_agent import ml_agent
from app.agents.reasoning_agent import reasoning_agent
from app.agents.report_agent import report_agent


# Supervisor routing function
def route_supervisor(state: MortalityAgentState):

    print("\nSUPERVISOR ROUTING DEBUG")
    print("-" * 60)

    print("State keys:", list(state.keys()))
    print("Input mode:", state.get("input_mode"))
    print("Decision:", state.get("supervisor_decision"))
    print("Error:", state.get("error"))

    if state.get("error"):
        print("Routing to END")
        return "end"

    decision = state.get("supervisor_decision")

    if decision == "data_agent":
        print("Routing confirmed: DATA AGENT")
        return "data_agent"

    if decision == "manual_input_agent":
        print("Routing confirmed: MANUAL INPUT AGENT")
        return "manual_input_agent"

    raise ValueError(
        f"Unexpected supervisor decision: {decision}"
    )

# Check errors after each agent
def check_error(state: MortalityAgentState):

    if state.get("error"):
        return "end"

    return "continue"


# Build complete mortality workflow
def build_mortality_graph():

    workflow = StateGraph(MortalityAgentState)

    # Register all seven agents
    workflow.add_node(
        "supervisor_agent", supervisor_agent
    )

    workflow.add_node(
        "data_agent", data_agent
    )

    workflow.add_node(
        "manual_input_agent", manual_input_agent
    )

    workflow.add_node(
        "clinical_agent", clinical_agent
    )

    workflow.add_node(
        "ml_agent", ml_agent
    )

    workflow.add_node(
        "reasoning_agent", reasoning_agent
    )

    workflow.add_node(
        "report_agent", report_agent
    )

    # Start with Supervisor Agent
    workflow.add_edge(
        START, "supervisor_agent"
    )

    # Select database or manual workflow
    workflow.add_conditional_edges(
        "supervisor_agent",
        route_supervisor,
        {
            "data_agent": "data_agent",
            "manual_input_agent": "manual_input_agent",
            "end": END,
        }
    )

    # Database route
    workflow.add_conditional_edges(
        "data_agent",
        check_error,
        {
            "continue": "clinical_agent",
            "end": END,
        }
    )

    # Manual route
    workflow.add_conditional_edges(
        "manual_input_agent",
        check_error,
        {
            "continue": "clinical_agent",
            "end": END,
        }
    )

    # Clinical Agent route
    workflow.add_conditional_edges(
        "clinical_agent",
        check_error,
        {
            "continue": "ml_agent",
            "end": END,
        }
    )

    # ML Agent route
    workflow.add_conditional_edges(
        "ml_agent",
        check_error,
        {
            "continue": "reasoning_agent",
            "end": END,
        }
    )

    # Reasoning Agent route
    workflow.add_conditional_edges(
        "reasoning_agent",
        check_error,
        {
            "continue": "report_agent",
            "end": END,
        }
    )

    # Complete workflow
    workflow.add_edge(
        "report_agent", END
    )

    return workflow.compile()


# Compile executable graph
mortality_graph = build_mortality_graph()
