"""Integration tests for bounded multi-iteration discovery orchestration."""

import asyncio
import json
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from agentic_scraper.agents.discovery import QueryReformulator
from agentic_scraper.interfaces.search import (
    SearchAuthenticationError,
    SearchProviderError,
)
from agentic_scraper.models.discovery import (
    DiscoveryBudget,
    DiscoveryStatus,
    DiscoveryStopReason,
    SearchQuery,
    SearchResult,
)
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.services.source_processing import SourceProcessor
from agentic_scraper.workflows.discovery import (
    build_discovery_graph,
    initial_discovery_state,
    run_discovery_workflow,
)
from tests.fakes import FakeStructuredOutputModel

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_TWO = 2


def _run[T](awaitable: Coroutine[Any, Any, T]) -> T:
    """Run one async workflow from a synchronous test."""
    return asyncio.run(awaitable)


class ScriptedSearchProvider:
    """Return one deterministic outcome per logical provider call."""

    def __init__(self, outcomes: list[str | Exception | None]) -> None:
        """Store outcomes in provider-call order."""
        self.outcomes = outcomes
        self.queries: list[SearchQuery] = []

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Correlate generated results with the received query."""
        self.queries.append(query)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return ()
        return (
            SearchResult(
                query_id=query.query_id,
                title="Public transport data",
                url=outcome,
                description="A structured catalogue of transport operators.",
                rank=1,
                provider="scripted",
                retrieved_at=_NOW,
            ),
        )


def _budget(**changes: object) -> DiscoveryBudget:
    values: dict[str, object] = {
        "max_iterations": 5,
        "max_queries": 5,
        "max_provider_calls": 5,
        "max_candidates": 10,
        "max_evaluations": 10,
        "max_reformulations": 0,
        "max_duration_seconds": 30,
        "max_stagnant_iterations": 3,
        "results_per_query": 5,
        "target_sources": 1,
    }
    values.update(changes)
    return DiscoveryBudget.model_validate(values)


@pytest.mark.integration
def test_discovery_succeeds_in_one_iteration(plan_ready: PlanReady) -> None:
    """One useful search should produce a traced, ranked DiscoveryResult."""
    provider = ScriptedSearchProvider(["https://data.example.org/operators.csv"])

    result = _run(
        run_discovery_workflow(
            plan_ready.plan,
            _budget(),
            provider,
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert result.status is DiscoveryStatus.COMPLETED
    assert result.stop_reason is DiscoveryStopReason.OBJECTIVE_REACHED
    assert result.statistics.queries_executed == 1
    assert result.statistics.sources_evaluated == 1
    assert result.sources[0].search_result_ids == (result.search_results[0].result_id,)
    assert result.sources[0].discovery_queries == (result.executed_queries[0].query_id,)


@pytest.mark.integration
def test_discovery_continues_after_empty_search(plan_ready: PlanReady) -> None:
    """An empty query should not discard progress or prevent a later query."""
    strategy = plan_ready.plan.search_strategy.model_copy(
        update={"queries": ("first empty query", "second useful query")}
    )
    plan = plan_ready.plan.model_copy(update={"search_strategy": strategy})
    provider = ScriptedSearchProvider([None, "https://data.example.org/operators.json"])

    result = _run(
        run_discovery_workflow(
            plan,
            _budget(),
            provider,
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert result.status is DiscoveryStatus.COMPLETED
    assert result.statistics.iterations == _TWO
    assert len(result.executed_queries) == _TWO
    assert len(result.sources) == 1


@pytest.mark.integration
def test_discovery_reformulates_and_preserves_plan_constraints(
    plan_ready: PlanReady,
) -> None:
    """A validated complementary query should drive a bounded second iteration."""
    reformulation = json.dumps(
        {
            "queries": [
                {
                    "query": "catalogue officiel transport Lubumbashi csv",
                    "language": "fr",
                    "rationale": "Target official French catalogues.",
                }
            ],
            "identified_gaps": ["French official catalogues were not represented."],
            "summary": "Added one constrained query.",
        }
    )
    reformulator = QueryReformulator(
        FakeStructuredOutputModel((reformulation,)),
        max_validation_attempts=1,
    )
    provider = ScriptedSearchProvider([None, "https://data.example.org/operators.csv"])

    result = _run(
        run_discovery_workflow(
            plan_ready.plan,
            _budget(max_reformulations=1),
            provider,
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
            reformulator=reformulator,
        )
    )

    assert result.status is DiscoveryStatus.COMPLETED
    assert result.statistics.reformulations == 1
    assert result.executed_queries[1].language == "fr"
    assert result.executed_queries[1].geographic_scope == (
        plan_ready.plan.search_strategy.geographic_scope
    )
    assert result.executed_queries[1].excluded_domains == (
        plan_ready.plan.collection_constraints.user.excluded_domains
    )


@pytest.mark.integration
def test_discovery_returns_partial_after_recoverable_search_error(
    plan_ready: PlanReady,
) -> None:
    """A later success should survive an earlier individual provider failure."""
    strategy = plan_ready.plan.search_strategy.model_copy(
        update={"queries": ("failing query", "working query")}
    )
    plan = plan_ready.plan.model_copy(update={"search_strategy": strategy})
    provider = ScriptedSearchProvider(
        [SearchProviderError("temporary"), "https://data.example.org/operators.csv"]
    )

    result = _run(
        run_discovery_workflow(
            plan,
            _budget(),
            provider,
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert result.status is DiscoveryStatus.PARTIAL
    assert len(result.sources) == 1
    assert "SearchProviderError" in result.errors[0]


@pytest.mark.integration
def test_discovery_stops_on_authentication_error(plan_ready: PlanReady) -> None:
    """Authentication failures are critical and must not consume later queries."""
    provider = ScriptedSearchProvider([SearchAuthenticationError("secret rejected")])

    result = _run(
        run_discovery_workflow(
            plan_ready.plan,
            _budget(),
            provider,
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert result.status is DiscoveryStatus.FAILED
    assert result.stop_reason is DiscoveryStopReason.CRITICAL_ERROR
    assert len(provider.queries) == 1
    assert "secret rejected" not in result.model_dump_json()


@pytest.mark.integration
def test_discovery_detects_no_progress_and_budget_exhaustion(
    plan_ready: PlanReady,
) -> None:
    """Deterministic no-progress and hard-budget routes should terminate loops."""
    strategy = plan_ready.plan.search_strategy.model_copy(
        update={"queries": ("empty one", "empty two")}
    )
    plan = plan_ready.plan.model_copy(update={"search_strategy": strategy})
    no_progress = _run(
        run_discovery_workflow(
            plan,
            _budget(max_stagnant_iterations=2),
            ScriptedSearchProvider([None, None]),
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )
    exhausted = _run(
        run_discovery_workflow(
            plan,
            _budget(max_iterations=1),
            ScriptedSearchProvider([None]),
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert no_progress.stop_reason is DiscoveryStopReason.NO_PROGRESS
    assert no_progress.status is DiscoveryStatus.NO_RESULTS
    assert exhausted.stop_reason is DiscoveryStopReason.BUDGET_EXHAUSTED
    assert exhausted.statistics.iterations == 1


@pytest.mark.integration
def test_discovery_rejects_uncorrelated_provider_results(plan_ready: PlanReady) -> None:
    """Provider output that changes query correlation is a critical contract breach."""

    class UncorrelatedProvider:
        async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
            del query
            return (
                SearchResult(
                    query_id=uuid4(),
                    title="Wrong result",
                    url="https://example.org/wrong",
                    rank=1,
                    provider="broken",
                    retrieved_at=_NOW,
                ),
            )

    result = _run(
        run_discovery_workflow(
            plan_ready.plan,
            _budget(),
            UncorrelatedProvider(),
            SourceProcessor(),
            SourceEvaluator(clock=lambda: _NOW),
        )
    )

    assert result.status is DiscoveryStatus.FAILED
    assert result.stop_reason is DiscoveryStopReason.CRITICAL_ERROR
    assert result.search_results == ()


@pytest.mark.integration
def test_discovery_subgraph_is_independently_invokable(plan_ready: PlanReady) -> None:
    """The compiled subgraph should expose its typed final state in isolation."""
    graph = build_discovery_graph(
        ScriptedSearchProvider([None]),
        SourceProcessor(),
        SourceEvaluator(clock=lambda: _NOW),
    )
    state = _run(graph.ainvoke(initial_discovery_state(plan_ready.plan, _budget())))

    assert state["plan"] == plan_ready.plan
    assert state["result"] is not None
    assert state["result"].stop_reason is DiscoveryStopReason.NO_PENDING_QUERIES
