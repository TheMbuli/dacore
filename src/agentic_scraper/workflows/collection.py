"""Main checkpointed workflow composing planning and discovery subgraphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agentic_scraper.models.discovery import (  # noqa: TC001 - state reflection
    DiscoveryBudget,
    DiscoveryResult,
)
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.requests import DatasetRequest  # noqa: TC001 - state reflection
from agentic_scraper.workflows.discovery import DiscoveryState, initial_discovery_state
from agentic_scraper.workflows.planning import (
    PlanningState,
    build_planning_graph,
    initial_planning_state,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from agentic_scraper.agents.planning import PlanningAgent


class CollectionWorkflowState(PlanningState):
    """Parent state shared with planning and exposing only discovery output."""

    discovery_result: DiscoveryResult | None


class CollectionWorkflowUpdate(TypedDict, total=False):
    """Partial update returned by the discovery wrapper node."""

    discovery_result: DiscoveryResult | None


def initial_collection_state(
    request: DatasetRequest,
    *,
    max_clarification_cycles: int,
) -> CollectionWorkflowState:
    """Create parent input compatible with the existing planning subgraph."""
    return CollectionWorkflowState(
        **initial_planning_state(
            request,
            max_clarification_cycles=max_clarification_cycles,
        ),
        discovery_result=None,
    )


def route_after_planning(state: CollectionWorkflowState) -> Literal["discover", "end"]:
    """Never enter discovery without a validated plan-ready outcome."""
    return "discover" if isinstance(state["planning_result"], PlanReady) else "end"


def build_collection_graph(
    planning_agent: PlanningAgent,
    discovery_graph: CompiledStateGraph[
        DiscoveryState,
        None,
        DiscoveryState,
        DiscoveryState,
    ],
    budget: DiscoveryBudget,
    *,
    checkpointer: InMemorySaver | None = None,
) -> CompiledStateGraph[
    CollectionWorkflowState,
    None,
    CollectionWorkflowState,
    CollectionWorkflowState,
]:
    """Compile the main graph with resumable planning and isolated discovery state."""
    planning_graph = build_planning_graph(
        planning_agent,
        inherit_parent_checkpointer=True,
    )

    async def run_discovery(state: CollectionWorkflowState) -> CollectionWorkflowUpdate:
        planning_result = state["planning_result"]
        if not isinstance(planning_result, PlanReady):
            msg = "discovery requires a validated collection plan"
            raise TypeError(msg)
        discovery_state = await discovery_graph.ainvoke(
            initial_discovery_state(planning_result.plan, budget)
        )
        result = discovery_state["result"]
        if result is None:
            msg = "discovery subgraph completed without a result"
            raise ValueError(msg)
        return {"discovery_result": result}

    graph = StateGraph(CollectionWorkflowState)
    graph.add_node("planning_subgraph", planning_graph)
    graph.add_node("discovery_subgraph", run_discovery)
    graph.add_edge(START, "planning_subgraph")
    graph.add_conditional_edges(
        "planning_subgraph",
        route_after_planning,
        {"discover": "discovery_subgraph", "end": END},
    )
    graph.add_edge("discovery_subgraph", END)
    resolved_checkpointer = checkpointer or InMemorySaver(
        serde=JsonPlusSerializer(pickle_fallback=True)
    )
    return graph.compile(checkpointer=resolved_checkpointer)
