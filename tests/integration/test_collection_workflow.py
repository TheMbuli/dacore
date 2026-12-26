"""Integration tests for planning-to-discovery subgraph composition."""

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import pytest
from langgraph.types import Command

from agentic_scraper.agents.planning import PlanningAgent
from agentic_scraper.models.discovery import DiscoveryBudget, SearchQuery, SearchResult
from agentic_scraper.models.planning import (
    ClarificationAnswer,
    ClarificationExchange,
    ClarificationRequired,
    ClarificationResponse,
    PlanningResult,
    PlanReady,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.scraping import (
    ScrapingRequest,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
    ScrapingStopReason,
)
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.services.source_processing import SourceProcessor
from agentic_scraper.workflows.collection import (
    CollectionWorkflowState,
    build_collection_graph,
    initial_collection_state,
    route_after_discovery,
)
from agentic_scraper.workflows.discovery import build_discovery_graph

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


class ReadyAgent(PlanningAgent):
    """Return one fixture plan correlated to the current request."""

    def __init__(self, result: PlanReady) -> None:
        """Store the reusable planning fixture."""
        self._result = result

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Return a request-correlated plan without external model access."""
        del clarification_history
        plan = self._result.plan.model_copy(update={"request_id": request.request_id})
        return self._result.model_copy(update={"plan": plan})


class ClarifyingAgent(ReadyAgent):
    """Request one clarification before returning a valid plan."""

    def __init__(self, clarification: ClarificationRequired, result: PlanReady) -> None:
        """Store the two deterministic planning outcomes."""
        super().__init__(result)
        self._clarification = clarification

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Return a clarification until its answer is present in state."""
        if not clarification_history:
            return self._clarification
        return super().plan(request, clarification_history)


class OneResultProvider:
    """Return one correlated structured source."""

    def __init__(self) -> None:
        """Track calls to prove discovery routing order."""
        self.calls = 0

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Return one source correlated to the executable query."""
        self.calls += 1
        return (
            SearchResult(
                query_id=query.query_id,
                title="Transport open data",
                url="https://data.example.org/operators.csv",
                rank=1,
                provider="fake",
                retrieved_at=_NOW,
            ),
        )


class FakeScrapingEngine:
    """Return a small validated terminal result without external adapters."""

    def __init__(self) -> None:
        """Track the request sent by the graph node."""
        self.request: ScrapingRequest | None = None

    async def run(self, request: ScrapingRequest) -> ScrapingResult:
        """Capture the provider-independent scraping request."""
        self.request = request
        now = datetime.now(UTC)
        return ScrapingResult(
            request_id=request.request_id,
            scraping_id=request.scraping_id,
            status=ScrapingStatus.NO_DOCUMENTS,
            statistics=ScrapingStatistics(
                sources_received=0,
                sources_processed=0,
                requests_attempted=0,
                successful_fetches=0,
                failed_fetches=0,
                skipped_sources=0,
                documents_created=0,
                total_download_bytes=0,
                duration_ms=0,
            ),
            stop_reason=ScrapingStopReason.NO_USABLE_DOCUMENTS,
            started_at=now,
            completed_at=now,
        )


@pytest.mark.integration
def test_main_graph_runs_discovery_only_after_validated_plan(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """The parent graph should retain planning state and expose DiscoveryResult."""
    budget = DiscoveryBudget(target_sources=1, max_reformulations=0)
    discovery = build_discovery_graph(
        OneResultProvider(),
        SourceProcessor(),
        SourceEvaluator(clock=lambda: _NOW),
    )
    graph = build_collection_graph(ReadyAgent(plan_ready), discovery, budget)
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    state = asyncio.run(
        graph.ainvoke(
            initial_collection_state(dataset_request, max_clarification_cycles=3),
            config,
        )
    )

    assert isinstance(state["planning_result"], PlanReady)
    assert state["discovery_result"] is not None
    assert state["discovery_result"].request_id == dataset_request.request_id
    assert len(state["discovery_result"].sources) == 1


@pytest.mark.integration
def test_main_graph_preserves_interrupt_resume_before_discovery(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
    clarification_required: ClarificationRequired,
) -> None:
    """Discovery must wait until the native planning interrupt has been resumed."""
    provider = OneResultProvider()
    discovery = build_discovery_graph(
        provider,
        SourceProcessor(),
        SourceEvaluator(clock=lambda: _NOW),
    )
    graph = build_collection_graph(
        ClarifyingAgent(clarification_required, plan_ready),
        discovery,
        DiscoveryBudget(target_sources=1, max_reformulations=0),
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    asyncio.run(
        graph.ainvoke(
            initial_collection_state(dataset_request, max_clarification_cycles=3),
            config,
        )
    )
    checkpoint = graph.get_state(config)
    assert provider.calls == 0
    assert any(task.interrupts for task in checkpoint.tasks)

    clarification = clarification_required.clarification
    response = ClarificationResponse(
        action="answer",
        request_id=clarification.request_id,
        clarification_id=clarification.clarification_id,
        answers=(
            ClarificationAnswer(
                question=clarification.questions[0],
                answer="Democratic Republic of the Congo",
            ),
        ),
    )
    state = asyncio.run(graph.ainvoke(Command(resume=response.model_dump(mode="json")), config))

    assert provider.calls == 1
    assert state["discovery_result"] is not None


@pytest.mark.integration
def test_main_graph_routes_discovery_sources_to_scraping_engine(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """The scraping node receives only validated plan and discovery contracts."""
    engine = FakeScrapingEngine()
    discovery = build_discovery_graph(
        OneResultProvider(),
        SourceProcessor(),
        SourceEvaluator(clock=lambda: _NOW),
    )
    graph = build_collection_graph(
        ReadyAgent(plan_ready),
        discovery,
        DiscoveryBudget(target_sources=1, max_reformulations=0),
        scraping_engine=engine,
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    state = asyncio.run(
        graph.ainvoke(
            initial_collection_state(dataset_request, max_clarification_cycles=3),
            config,
        )
    )

    assert engine.request is not None
    assert engine.request.sources == state["selected_sources"]
    assert state["scraping_result"].status is ScrapingStatus.NO_DOCUMENTS
    assert state["collection_statistics"].documents_created == 0


def test_collection_routes_empty_discovery_to_end() -> None:
    """Empty discovery results never invoke scraping."""
    state = cast("CollectionWorkflowState", {"discovery_result": None})
    assert route_after_discovery(state) == "end"
