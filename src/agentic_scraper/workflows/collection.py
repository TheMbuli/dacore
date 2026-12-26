"""Main checkpointed workflow composing planning and discovery subgraphs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agentic_scraper.models.discovery import (  # noqa: TC001 - state reflection
    DiscoveredSource,
    DiscoveryBudget,
    DiscoveryResult,
)
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.requests import DatasetRequest  # noqa: TC001 - state reflection
from agentic_scraper.models.scraping import (
    DocumentReference,
    ScrapingBudget,
    ScrapingError,
    ScrapingRequest,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
)
from agentic_scraper.workflows.discovery import DiscoveryState, initial_discovery_state
from agentic_scraper.workflows.planning import (
    PlanningState,
    build_planning_graph,
    initial_planning_state,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from agentic_scraper.agents.planning import PlanningAgent


class ScrapingRunner(Protocol):
    """Minimal engine boundary required by the workflow node."""

    async def run(self, request: ScrapingRequest) -> ScrapingResult:
        """Run one validated scraping mission."""
        ...


class CollectionWorkflowState(PlanningState):
    """Checkpoint-safe state shared by planning, discovery, and scraping."""

    discovery_result: DiscoveryResult | None
    selected_sources: tuple[DiscoveredSource, ...]
    scraping_result: ScrapingResult | None
    collection_status: ScrapingStatus | None
    collection_errors: tuple[ScrapingError, ...]
    collection_statistics: ScrapingStatistics | None
    document_references: tuple[DocumentReference, ...]


class CollectionWorkflowUpdate(TypedDict, total=False):
    """Partial updates emitted by collection nodes."""

    discovery_result: DiscoveryResult | None
    selected_sources: tuple[DiscoveredSource, ...]
    scraping_result: ScrapingResult | None
    collection_status: ScrapingStatus | None
    collection_errors: tuple[ScrapingError, ...]
    collection_statistics: ScrapingStatistics | None
    document_references: tuple[DocumentReference, ...]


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
        selected_sources=(),
        scraping_result=None,
        collection_status=None,
        collection_errors=(),
        collection_statistics=None,
        document_references=(),
    )


def route_after_planning(state: CollectionWorkflowState) -> Literal["discover", "end"]:
    """Never enter discovery without a validated plan-ready outcome."""
    return "discover" if isinstance(state["planning_result"], PlanReady) else "end"


def route_after_discovery(state: CollectionWorkflowState) -> Literal["scrape", "end"]:
    """Only scrape sources that discovery validated as usable."""
    result = state["discovery_result"]
    return "scrape" if result is not None and bool(result.sources) else "end"


def build_scraping_request(
    plan: PlanReady,
    discovery: DiscoveryResult,
    *,
    created_at: datetime | None = None,
) -> ScrapingRequest:
    """Transform discovery output into a bounded, provenance-preserving mission."""
    resolved_created_at = created_at or datetime.now(UTC)
    constraints = plan.plan.collection_constraints
    max_pages = constraints.operational.max_pages or 100
    max_sources = constraints.operational.max_sources
    sources = discovery.sources[:max_sources] if max_sources is not None else discovery.sources
    return ScrapingRequest(
        request_id=discovery.request_id,
        sources=sources,
        constraints=constraints,
        created_at=resolved_created_at,
        budget=ScrapingBudget(
            max_pages=max_pages,
            max_requests=max_pages,
            max_duration_seconds=300,
            max_total_download_bytes=100_000_000,
            max_response_bytes=5_000_000,
            max_concurrent_requests=4,
        ),
    )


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
    scraping_engine: ScrapingRunner | None = None,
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
        return {
            "discovery_result": result,
            "selected_sources": result.sources,
            "collection_status": ScrapingStatus.NO_DOCUMENTS if not result.sources else None,
            "collection_errors": (),
        }

    async def run_scraping(state: CollectionWorkflowState) -> CollectionWorkflowUpdate:
        discovery = state["discovery_result"]
        plan_result = state["planning_result"]
        if discovery is None or not isinstance(plan_result, PlanReady):
            msg = "scraping requires validated discovery and planning results"
            raise ValueError(msg)
        if not discovery.sources:
            return {
                "scraping_result": None,
                "collection_status": ScrapingStatus.NO_DOCUMENTS,
                "collection_errors": (),
                "document_references": (),
            }
        if scraping_engine is None:
            msg = "scraping engine was not composed"
            raise RuntimeError(msg)
        result = await scraping_engine.run(build_scraping_request(plan_result, discovery))
        return {
            "scraping_result": result,
            "collection_status": result.status,
            "collection_errors": result.errors,
            "collection_statistics": result.statistics,
            "document_references": tuple(
                reference
                for document in result.documents
                for reference in (document.raw_document, document.processed_document)
                if reference is not None
            ),
        }

    graph = StateGraph(CollectionWorkflowState)
    graph.add_node("planning_subgraph", planning_graph)
    graph.add_node("discovery_subgraph", run_discovery)
    graph.add_node("scraping", run_scraping)
    graph.add_edge(START, "planning_subgraph")
    graph.add_conditional_edges(
        "planning_subgraph",
        route_after_planning,
        {"discover": "discovery_subgraph", "end": END},
    )
    graph.add_conditional_edges(
        "discovery_subgraph",
        lambda state: (
            "scrape"
            if scraping_engine is not None and route_after_discovery(state) == "scrape"
            else "end"
        ),
        {"scrape": "scraping", "end": END},
    )
    graph.add_edge("scraping", END)
    resolved_checkpointer = checkpointer or InMemorySaver(
        serde=JsonPlusSerializer(pickle_fallback=True)
    )
    return graph.compile(checkpointer=resolved_checkpointer)
