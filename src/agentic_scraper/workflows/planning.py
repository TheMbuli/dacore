"""LangGraph workflow for resumable human-in-the-loop collection planning."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, cast
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import TypeAdapter

from agentic_scraper.models.planning import (
    ClarificationExchange,
    ClarificationRequest,
    ClarificationRequired,
    ClarificationResponse,
    PlanningOutcome,
    PlanningResult,
    PlanningTerminated,
)
from agentic_scraper.models.requests import DatasetRequest  # noqa: TC001 - runtime reflection

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph

    from agentic_scraper.agents.planning import PlanningAgent

PlanningRoute = Literal["plan_ready", "clarification_required", "planning_terminated"]
_PLANNING_RESULT_ADAPTER: TypeAdapter[PlanningResult] = TypeAdapter(
    cast("type[PlanningResult]", PlanningResult)
)
_CLARIFICATION_RESPONSE_ADAPTER = TypeAdapter(ClarificationResponse)
_END_NODE: Literal["__end__"] = "__end__"


class PlanningState(TypedDict):
    """Minimal checkpointed state required by a resumable planning session."""

    original_request: DatasetRequest
    normalized_prompt: str
    planning_result: PlanningOutcome | None
    clarification_history: tuple[ClarificationExchange, ...]
    clarification_cycles: int
    max_clarification_cycles: int
    route: PlanningRoute | None


class PlanningStateUpdate(TypedDict, total=False):
    """Partial state update returned by a workflow node."""

    normalized_prompt: str
    planning_result: PlanningOutcome | None
    clarification_history: tuple[ClarificationExchange, ...]
    clarification_cycles: int
    route: PlanningRoute | None


def initial_planning_state(
    request: DatasetRequest,
    *,
    max_clarification_cycles: int,
) -> PlanningState:
    """Create the initial state while preserving the unmodified user request."""
    return {
        "original_request": request,
        "normalized_prompt": request.prompt,
        "planning_result": None,
        "clarification_history": (),
        "clarification_cycles": 0,
        "max_clarification_cycles": max_clarification_cycles,
        "route": None,
    }


def normalize_request_node(state: PlanningState) -> PlanningStateUpdate:
    """Normalize original prompt whitespace deterministically."""
    return {"normalized_prompt": " ".join(state["original_request"].prompt.split())}


def validate_planning_result_node(state: PlanningState) -> PlanningStateUpdate:
    """Validate model output, enforce cycle limits, and select a terminal route."""
    result = state["planning_result"]
    if result is None:
        msg = "planning agent did not produce a result"
        raise ValueError(msg)
    validated_result = _PLANNING_RESULT_ADAPTER.validate_python(result)
    if isinstance(validated_result, ClarificationRequired):
        if state["clarification_cycles"] >= state["max_clarification_cycles"]:
            terminated = PlanningTerminated(
                status="planning_terminated",
                request_id=state["original_request"].request_id,
                reason="clarification_limit_reached",
                message="The maximum number of clarification cycles was reached.",
                clarification_history=state["clarification_history"],
            )
            return {"planning_result": terminated, "route": "planning_terminated"}
        return {"planning_result": validated_result, "route": "clarification_required"}
    return {"planning_result": validated_result, "route": "plan_ready"}


def route_planning_result(state: PlanningState) -> PlanningRoute:
    """Return the route selected by deterministic validation."""
    route = state["route"]
    if route is None:
        msg = "planning route has not been selected"
        raise ValueError(msg)
    return route


def validate_clarification_response(
    response: ClarificationResponse,
    request: ClarificationRequest,
) -> None:
    """Ensure a human response belongs to and fully answers the pending request."""
    if response.request_id != request.request_id:
        msg = "clarification response belongs to a different dataset request"
        raise ValueError(msg)
    if response.clarification_id != request.clarification_id:
        msg = "clarification response is stale or belongs to another clarification"
        raise ValueError(msg)
    if response.action == "cancel":
        return
    expected_questions = set(request.questions)
    answered_questions = {answer.question for answer in response.answers}
    if answered_questions != expected_questions:
        missing = sorted(expected_questions.difference(answered_questions))
        unexpected = sorted(answered_questions.difference(expected_questions))
        details = []
        if missing:
            details.append(f"missing answers: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected questions: {', '.join(unexpected)}")
        msg = "; ".join(details)
        raise ValueError(msg)


def human_clarification_node(
    state: PlanningState,
) -> Command[Literal["planning_agent", "__end__"]]:
    """Pause for typed human input, then update history or cancel the session."""
    result = state["planning_result"]
    if not isinstance(result, ClarificationRequired):
        msg = "human clarification requires a pending clarification request"
        raise TypeError(msg)
    clarification = result.clarification

    # This node restarts on resume, so every operation before interrupt must remain pure.
    raw_response = interrupt(
        {
            "clarification": clarification.model_dump(mode="json"),
            "cycle": state["clarification_cycles"] + 1,
        },
        response_schema=ClarificationResponse,
    )
    response = _CLARIFICATION_RESPONSE_ADAPTER.validate_python(raw_response)
    validate_clarification_response(response, clarification)

    if response.action == "cancel":
        terminated = PlanningTerminated(
            status="planning_terminated",
            request_id=state["original_request"].request_id,
            reason="cancelled",
            message="Planning was cancelled by the user.",
            clarification_history=state["clarification_history"],
        )
        return Command(
            update={"planning_result": terminated, "route": "planning_terminated"},
            goto=_END_NODE,
        )

    exchange = ClarificationExchange(request=clarification, response=response)
    return Command(
        update={
            "planning_result": None,
            "clarification_history": (*state["clarification_history"], exchange),
            "clarification_cycles": state["clarification_cycles"] + 1,
            "route": None,
        },
        goto="planning_agent",
    )


def build_planning_graph(
    agent: PlanningAgent,
    *,
    checkpointer: InMemorySaver | None = None,
    inherit_parent_checkpointer: bool = False,
) -> CompiledStateGraph[PlanningState, None, PlanningState, PlanningState]:
    """Build a resumable planning graph using an explicitly injected agent."""

    def run_planning_agent(state: PlanningState) -> PlanningStateUpdate:
        normalized_request = state["original_request"].model_copy(
            update={"prompt": state["normalized_prompt"]}
        )
        return {
            "planning_result": agent.plan(
                normalized_request,
                state["clarification_history"],
            )
        }

    graph = StateGraph(PlanningState)
    graph.add_node("normalize_request", normalize_request_node)
    graph.add_node("planning_agent", run_planning_agent)
    graph.add_node("validate_planning_result", validate_planning_result_node)
    graph.add_node(
        "human_clarification",
        human_clarification_node,
        destinations=("planning_agent", END),
    )
    graph.add_edge(START, "normalize_request")
    graph.add_edge("normalize_request", "planning_agent")
    graph.add_edge("planning_agent", "validate_planning_result")
    graph.add_conditional_edges(
        "validate_planning_result",
        route_planning_result,
        {
            "plan_ready": END,
            "clarification_required": "human_clarification",
            "planning_terminated": END,
        },
    )
    resolved_checkpointer = None if inherit_parent_checkpointer else checkpointer or InMemorySaver()
    return graph.compile(checkpointer=resolved_checkpointer)


def run_planning_workflow(request: DatasetRequest, agent: PlanningAgent) -> PlanningOutcome:
    """Run once and return either a terminal result or the pending clarification."""
    graph = build_planning_graph(agent)
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}
    output = graph.invoke(
        initial_planning_state(request, max_clarification_cycles=3),
        config,
        version="v2",
    )
    result = output.value["planning_result"]
    if result is None:
        msg = "planning workflow completed without a result"
        raise ValueError(msg)
    return result
