"""LangGraph workflow for normalized and validated collection planning."""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import TypeAdapter

from agentic_scraper.agents.planning import PlanningAgent
from agentic_scraper.models.planning import PlanningResult, PlanReady
from agentic_scraper.models.requests import DatasetRequest

PlanningRoute = Literal["plan_ready", "clarification_required"]
_PLANNING_RESULT_ADAPTER: TypeAdapter[PlanningResult] = TypeAdapter(
    PlanningResult  # type: ignore[arg-type]  # Pydantic supports annotated discriminated unions.
)


class PlanningState(TypedDict):
    """Minimal state required during the planning phase."""

    request: DatasetRequest
    normalized_prompt: str
    planning_result: PlanningResult | None
    route: PlanningRoute | None


class PlanningStateUpdate(TypedDict, total=False):
    """Partial state update returned by a workflow node."""

    request: DatasetRequest
    normalized_prompt: str
    planning_result: PlanningResult | None
    route: PlanningRoute | None


def normalize_request_node(state: PlanningState) -> PlanningStateUpdate:
    """Normalize user prompt whitespace deterministically."""
    return {"normalized_prompt": " ".join(state["request"].prompt.split())}


def validate_planning_result_node(state: PlanningState) -> PlanningStateUpdate:
    """Validate model output and select the deterministic terminal route."""
    result = state["planning_result"]
    if result is None:
        msg = "planning agent did not produce a result"
        raise ValueError(msg)
    validated_result = _PLANNING_RESULT_ADAPTER.validate_python(result)
    route: PlanningRoute = (
        "plan_ready" if isinstance(validated_result, PlanReady) else "clarification_required"
    )
    return {"planning_result": validated_result, "route": route}


def route_planning_result(state: PlanningState) -> PlanningRoute:
    """Return the route selected by deterministic validation."""
    route = state["route"]
    if route is None:
        msg = "planning route has not been selected"
        raise ValueError(msg)
    return route


def build_planning_graph(
    agent: PlanningAgent,
) -> CompiledStateGraph[PlanningState, None, PlanningState, PlanningState]:
    """Build a planning graph using an explicitly injected agent."""

    def run_planning_agent(state: PlanningState) -> PlanningStateUpdate:
        normalized_request = state["request"].model_copy(
            update={"prompt": state["normalized_prompt"]}
        )
        return {"planning_result": agent.plan(normalized_request)}

    graph = StateGraph(PlanningState)
    graph.add_node("normalize_request", normalize_request_node)
    graph.add_node("planning_agent", run_planning_agent)
    graph.add_node("validate_planning_result", validate_planning_result_node)
    graph.add_edge(START, "normalize_request")
    graph.add_edge("normalize_request", "planning_agent")
    graph.add_edge("planning_agent", "validate_planning_result")
    graph.add_conditional_edges(
        "validate_planning_result",
        route_planning_result,
        {"plan_ready": END, "clarification_required": END},
    )
    return graph.compile()


def run_planning_workflow(request: DatasetRequest, agent: PlanningAgent) -> PlanningResult:
    """Run the planning workflow and return its validated terminal result."""
    graph = build_planning_graph(agent)
    final_state = graph.invoke(
        {
            "request": request,
            "normalized_prompt": request.prompt,
            "planning_result": None,
            "route": None,
        }
    )
    result = final_state["planning_result"]
    if result is None:
        msg = "planning workflow completed without a result"
        raise ValueError(msg)
    return _PLANNING_RESULT_ADAPTER.validate_python(result)
