"""Integration tests for the minimal LangGraph workflow."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from agentic_scraper.__main__ import main
from agentic_scraper.agents.discovery import QueryReformulator
from agentic_scraper.agents.planning import PlanningAgent
from agentic_scraper.infrastructure.sqlite_sessions import SQLiteSessionRepository
from agentic_scraper.interfaces.structured_output import ModelUnavailableError
from agentic_scraper.models.collection_sessions import CollectionSessionFilter, CollectionStatus
from agentic_scraper.models.discovery import SearchQuery, SearchResult
from agentic_scraper.models.planning import (
    ClarificationExchange,
    ClarificationRequired,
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
from agentic_scraper.services.collection_sessions import CollectionSessionService
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.workflows.collection import ScrapingRunner
from agentic_scraper.workflows.planning import (
    build_planning_graph,
    initial_planning_state,
    run_planning_workflow,
)
from agentic_scraper.workflows.request_normalization import normalize_dataset_request
from tests.fakes import FakeStructuredOutputModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig

    from agentic_scraper.workflows.collection import ScrapingRunner


class StaticModel:
    """Return one serialized planning result and capture the normalized prompt."""

    def __init__(self, result: PlanningResult) -> None:
        """Store the result returned by every completion."""
        self._result = result
        self.user_prompt = ""

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Mapping[str, object],
    ) -> str:
        """Return the configured result."""
        assert system_prompt
        assert json_schema
        self.user_prompt = user_prompt
        return self._result.model_dump_json()


class ResultAgent(PlanningAgent):
    """CLI test agent that aligns fixture correlation with the generated request."""

    def __init__(self, result: PlanningResult) -> None:
        """Store the planning result fixture."""
        self._result = result
        self.call_count = 0

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Return the fixture with the CLI-generated request identifier."""
        self.call_count += 1
        del clarification_history
        if isinstance(self._result, PlanReady):
            plan = self._result.plan.model_copy(update={"request_id": request.request_id})
            return self._result.model_copy(update={"plan": plan})
        clarification = self._result.clarification.model_copy(
            update={"request_id": request.request_id}
        )
        return self._result.model_copy(update={"clarification": clarification})


class ClarifyingResultAgent(ResultAgent):
    """Request one clarification, then return the configured plan."""

    def __init__(self, clarification: ClarificationRequired, plan: PlanReady) -> None:
        """Store the clarification and the resumed plan."""
        super().__init__(plan)
        self._clarification = clarification

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Switch deterministically from clarification to plan-ready."""
        if clarification_history:
            return super().plan(request, clarification_history)
        clarification = self._clarification.clarification.model_copy(
            update={"request_id": request.request_id}
        )
        return self._clarification.model_copy(update={"clarification": clarification})


class FailingAgent(PlanningAgent):
    """CLI test agent that simulates an unavailable provider."""

    def __init__(self) -> None:
        """Create an agent without a model because every call fails."""

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Raise a provider availability failure."""
        del request, clarification_history
        msg = "offline"
        raise ModelUnavailableError(msg)


class CliSearchProvider:
    """Return enough correlated structured sources to meet the default target."""

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Build deterministic results without Internet access."""
        return tuple(
            SearchResult(
                query_id=query.query_id,
                title=f"Transport source {index}",
                url=f"https://data{index}.example.org/operators.csv",
                rank=index,
                provider="cli-fake",
                retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
            for index in range(1, query.max_results + 1)
        )


class CliScrapingEngine:
    """Produce a deterministic empty terminal result for CLI composition tests."""

    async def run(self, request: ScrapingRequest) -> ScrapingResult:
        """Return a validated result correlated to the mission."""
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
def test_workflow_returns_structured_result(dataset_request: DatasetRequest) -> None:
    """The compiled graph should return a validated structured result."""
    result = normalize_dataset_request(dataset_request)

    assert result.original_query == dataset_request.query
    assert result.normalized_query == "Find public transport data for Lubumbashi."


@pytest.mark.integration
def test_planning_workflow_routes_plan_ready(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """A complete result should traverse normalization and the plan-ready route."""
    model = StaticModel(plan_ready)
    agent = PlanningAgent(model, max_validation_attempts=1)
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    output = build_planning_graph(agent).invoke(
        initial_planning_state(dataset_request, max_clarification_cycles=3),
        config,
        version="v2",
    )
    final_state = output.value

    assert final_state["route"] == "plan_ready"
    assert "Find public transport data for Lubumbashi." in model.user_prompt


@pytest.mark.integration
def test_planning_workflow_routes_clarification(
    clarification_required: ClarificationRequired,
) -> None:
    """An ambiguous result should terminate on the clarification route."""
    ambiguous_request = DatasetRequest(
        request_id=clarification_required.clarification.request_id,
        prompt="Create a dataset of local suppliers.",
    )
    agent = PlanningAgent(StaticModel(clarification_required), max_validation_attempts=1)

    result = run_planning_workflow(ambiguous_request, agent)

    assert isinstance(result, ClarificationRequired)


@pytest.mark.integration
def test_cli_prints_planning_json(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI should execute planning and emit machine-readable output."""
    exit_code = main(
        ["  Find   data for Lubumbashi.  ", "--language", "en"],
        agent=ResultAgent(plan_ready),
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["status"] == "plan_ready"


@pytest.mark.integration
def test_cli_reports_provider_failure(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI should report provider failures without a traceback."""
    exit_code = main(["Find data"], agent=FailingAgent())

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Planning failed: offline" in captured.err


@pytest.mark.integration
def test_cli_runs_discovery_and_prints_progress(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The opt-in CLI mode should emit DiscoveryResult JSON and a progress summary."""
    exit_code = main(
        ["Find transport data", "--discover"],
        agent=ResultAgent(plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
    )

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert exit_code == 0
    assert output["status"] == "completed"
    assert output["stop_reason"] == "objective_reached"
    assert "Discovery progress:" in captured.err


@pytest.mark.integration
def test_cli_runs_full_collection_with_injected_engine(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The collection mode emits the scraping result and a bounded progress summary."""
    exit_code = main(
        ["Find transport data", "--collect"],
        agent=ResultAgent(plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
        scraping_engine=CliScrapingEngine(),
    )

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert exit_code == 0
    assert output["status"] == "no_documents"
    assert "Collection progress:" in captured.err


@pytest.mark.integration
def test_cli_composes_production_runner_when_not_injected(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production mode obtains the runner from the composition root lazily."""

    @asynccontextmanager
    async def fake_composition(_settings: object) -> AsyncIterator[ScrapingRunner]:
        yield CliScrapingEngine()

    monkeypatch.setattr("agentic_scraper.__main__.create_scraping_runner", fake_composition)
    exit_code = main(
        ["Find transport data", "--collect"],
        agent=ResultAgent(plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
    )

    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert json.loads(captured.out)["status"] == "no_documents"


@pytest.mark.integration
def test_cli_persists_collection_session(
    plan_ready: PlanReady,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The production CLI boundary persists collection lifecycle metadata."""
    service = CollectionSessionService(SQLiteSessionRepository(tmp_path / "sessions.sqlite3"))
    exit_code = main(
        ["Find transport data", "--collect"],
        agent=ResultAgent(plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
        scraping_engine=CliScrapingEngine(),
        session_service=service,
        persist_sessions=True,
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_documents"
    sessions = asyncio.run(service.list(CollectionSessionFilter(limit=1)))
    assert len(sessions) == 1
    assert sessions[0].status is CollectionStatus.PARTIAL_SUCCESS


@pytest.mark.integration
def test_cli_collection_resumes_clarification_in_langgraph(
    plan_ready: PlanReady,
    clarification_required: ClarificationRequired,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Collection mode resumes its native graph interrupt before scraping."""
    exit_code = main(
        ["Find transport data", "--collect", "--interactive"],
        agent=ClarifyingResultAgent(clarification_required, plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
        scraping_engine=CliScrapingEngine(),
        input_func=lambda _prompt: "Democratic Republic of the Congo",
    )

    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert json.loads(captured.out)["status"] == "no_documents"


@pytest.mark.integration
def test_persisted_collection_session_returns_to_planning_after_clarification(
    plan_ready: PlanReady,
    clarification_required: ClarificationRequired,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A resumed interactive collection records the planning transition before discovery."""
    service = CollectionSessionService(SQLiteSessionRepository(tmp_path / "sessions.sqlite3"))
    exit_code = main(
        ["Find transport data", "--collect", "--interactive"],
        agent=ClarifyingResultAgent(clarification_required, plan_ready),
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
        scraping_engine=CliScrapingEngine(),
        input_func=lambda _prompt: "Democratic Republic of the Congo",
        session_service=service,
        persist_sessions=True,
    )

    assert exit_code == 0, capsys.readouterr().err
    sessions = asyncio.run(service.list(CollectionSessionFilter(limit=1)))
    assert len(sessions) == 1
    assert sessions[0].status is CollectionStatus.PARTIAL_SUCCESS
    assert [item.status for item in asyncio.run(service.history(sessions[0].session_id))] == [
        CollectionStatus.CREATED,
        CollectionStatus.PLANNING,
        CollectionStatus.AWAITING_CLARIFICATION,
        CollectionStatus.PLANNING,
        CollectionStatus.DISCOVERING,
        CollectionStatus.SCRAPING,
        CollectionStatus.PARTIAL_SUCCESS,
    ]


@pytest.mark.integration
def test_cli_collect_noninteractive_returns_clarification_json(
    clarification_required: ClarificationRequired,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-interactive collection preserves the clarification contract."""
    agent = ResultAgent(clarification_required)
    exit_code = main(
        ["Find transport data", "--collect"],
        agent=agent,
        search_provider=CliSearchProvider(),
        source_evaluator=SourceEvaluator(),
        reformulator=QueryReformulator(
            FakeStructuredOutputModel(()),
            max_validation_attempts=1,
        ),
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "clarification_required"
    assert agent.call_count == 1
