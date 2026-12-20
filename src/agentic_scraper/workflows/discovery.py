"""Bounded LangGraph subgraph orchestrating provider-independent source discovery."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from agentic_scraper.agents.discovery import (
    InvalidQueryReformulationError,
    QueryReformulator,
)
from agentic_scraper.interfaces.search import (
    SearchAuthenticationError,
    SearchProvider,
    SearchProviderError,
)
from agentic_scraper.interfaces.structured_output import ModelProviderError
from agentic_scraper.models.discovery import (
    DiscoveredSource,
    DiscoveryAction,
    DiscoveryBudget,
    DiscoveryDecision,
    DiscoveryProgress,
    DiscoveryResult,
    DiscoveryStatistics,
    DiscoveryStatus,
    DiscoveryStopReason,
    ManagedSearchQuery,
    SearchResult,
)
from agentic_scraper.models.planning import CollectionPlan  # noqa: TC001 - state reflection
from agentic_scraper.models.source_evaluation import (  # noqa: TC001 - state reflection
    EvaluatedSource,
    SourceEvaluationResult,
)
from agentic_scraper.models.source_processing import SourceCandidate, SourceProcessingResult
from agentic_scraper.services.query_management import QueryManager
from agentic_scraper.services.source_processing import SourceProcessingError, SourceProcessor
from agentic_scraper.services.source_registry import SourceRegistry

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.graph.state import CompiledStateGraph

    from agentic_scraper.services.source_evaluation import SourceEvaluator

_LOGGER = logging.getLogger(__name__)
DiscoveryRoute = Literal["continue", "reformulate", "complete"]
_MINIMUM_DIVERSE_SOURCE_TYPES = 2


class DiscoveryState(TypedDict):
    """Checkpoint-safe state required during one discovery run."""

    plan: CollectionPlan
    budget: DiscoveryBudget
    pending_queries: tuple[ManagedSearchQuery, ...]
    executed_queries: tuple[ManagedSearchQuery, ...]
    current_query: ManagedSearchQuery | None
    current_results: tuple[SearchResult, ...]
    search_results: tuple[SearchResult, ...]
    candidates: tuple[SourceCandidate, ...]
    evaluated_sources: tuple[EvaluatedSource, ...]
    current_processing: SourceProcessingResult | None
    current_evaluation: SourceEvaluationResult | None
    progress: DiscoveryProgress
    statistics: DiscoveryStatistics
    coverage_gaps: tuple[str, ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    critical_error: bool
    decision: DiscoveryDecision | None
    result: DiscoveryResult | None
    started_at: datetime
    started_monotonic: float


class DiscoveryStateUpdate(TypedDict, total=False):
    """Partial state update emitted by discovery nodes."""

    pending_queries: tuple[ManagedSearchQuery, ...]
    executed_queries: tuple[ManagedSearchQuery, ...]
    current_query: ManagedSearchQuery | None
    current_results: tuple[SearchResult, ...]
    search_results: tuple[SearchResult, ...]
    candidates: tuple[SourceCandidate, ...]
    evaluated_sources: tuple[EvaluatedSource, ...]
    current_processing: SourceProcessingResult | None
    current_evaluation: SourceEvaluationResult | None
    progress: DiscoveryProgress
    statistics: DiscoveryStatistics
    coverage_gaps: tuple[str, ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    critical_error: bool
    decision: DiscoveryDecision | None
    result: DiscoveryResult | None


def initial_discovery_state(
    plan: CollectionPlan,
    budget: DiscoveryBudget,
    *,
    clock: Callable[[], datetime] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> DiscoveryState:
    """Build an isolated initial state while preserving the immutable plan."""
    now = (clock or (lambda: datetime.now(UTC)))()
    return {
        "plan": plan,
        "budget": budget,
        "pending_queries": (),
        "executed_queries": (),
        "current_query": None,
        "current_results": (),
        "search_results": (),
        "candidates": (),
        "evaluated_sources": (),
        "current_processing": None,
        "current_evaluation": None,
        "progress": DiscoveryProgress(
            unique_sources=0,
            relevant_sources=0,
            pending_queries=0,
        ),
        "statistics": DiscoveryStatistics(),
        "coverage_gaps": (),
        "warnings": (),
        "errors": (),
        "critical_error": False,
        "decision": None,
        "result": None,
        "started_at": now,
        "started_monotonic": monotonic(),
    }


def build_discovery_graph(  # noqa: C901, PLR0913, PLR0915 - graph composition closure
    search_provider: SearchProvider,
    source_processor: SourceProcessor,
    source_evaluator: SourceEvaluator,
    *,
    reformulator: QueryReformulator | None = None,
    query_manager: QueryManager | None = None,
    source_registry: SourceRegistry | None = None,
    clock: Callable[[], datetime] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> CompiledStateGraph[DiscoveryState, None, DiscoveryState, DiscoveryState]:
    """Compile an independently testable discovery subgraph with injected boundaries."""
    manager = query_manager or QueryManager()
    registry = source_registry or SourceRegistry()
    resolved_clock = clock or (lambda: datetime.now(UTC))

    def initialize(state: DiscoveryState) -> DiscoveryStateUpdate:
        update = manager.initialize(
            state["plan"],
            max_results=state["budget"].results_per_query,
        )
        pending = update.pending[: state["budget"].max_queries]
        return {
            "pending_queries": pending,
            "warnings": (*state["warnings"], *update.warnings),
            "progress": state["progress"].model_copy(update={"pending_queries": len(pending)}),
        }

    def select_query(state: DiscoveryState) -> DiscoveryStateUpdate:
        current, remaining = manager.select(state["pending_queries"])
        statistics = state["statistics"]
        if current is not None:
            statistics = statistics.model_copy(update={"iterations": statistics.iterations + 1})
        return {
            "current_query": current,
            "pending_queries": remaining,
            "current_results": (),
            "current_processing": None,
            "current_evaluation": None,
            "statistics": statistics,
            "progress": state["progress"].model_copy(update={"new_sources_in_iteration": 0}),
        }

    async def execute_search(state: DiscoveryState) -> DiscoveryStateUpdate:
        current = state["current_query"]
        if current is None:
            return {}
        stats = state["statistics"].model_copy(
            update={
                "queries_executed": state["statistics"].queries_executed + 1,
                "provider_calls": state["statistics"].provider_calls + 1,
            }
        )
        executed = (*state["executed_queries"], current)
        try:
            results = await search_provider.search(current.query)
        except SearchProviderError as error:
            label = type(error).__name__
            _LOGGER.warning("Discovery search failed error_type=%s", label)
            return {
                "executed_queries": executed,
                "statistics": stats,
                "errors": (*state["errors"], f"Search query failed: {label}."),
                "critical_error": isinstance(error, SearchAuthenticationError),
            }
        if any(result.query_id != current.query.query_id for result in results):
            return {
                "executed_queries": executed,
                "statistics": stats,
                "errors": (*state["errors"], "Search provider returned uncorrelated results."),
                "critical_error": True,
            }
        result_ids = [result.result_id for result in results]
        if len(result_ids) != len(set(result_ids)) or len(results) > current.query.max_results:
            return {
                "executed_queries": executed,
                "statistics": stats,
                "errors": (*state["errors"], "Search provider violated its result contract."),
                "critical_error": True,
            }
        stats = stats.model_copy(
            update={"search_results_received": stats.search_results_received + len(results)}
        )
        return {
            "executed_queries": executed,
            "current_results": results,
            "search_results": (*state["search_results"], *results),
            "statistics": stats,
        }

    def process_results(state: DiscoveryState) -> DiscoveryStateUpdate:
        if not state["current_results"]:
            return {}
        try:
            processed = source_processor.process(state["current_results"], state["plan"])
        except SourceProcessingError as error:
            return {
                "errors": (
                    *state["errors"],
                    f"Source processing failed: {type(error).__name__}.",
                ),
                "critical_error": True,
            }
        plan_source_limit = state["plan"].collection_constraints.operational.max_sources
        candidate_limit = state["budget"].max_candidates
        if plan_source_limit is not None:
            candidate_limit = min(candidate_limit, plan_source_limit)
        merged = registry.merge_candidates(
            state["candidates"],
            processed.candidates,
            max_candidates=candidate_limit,
        )
        remaining = max(
            state["budget"].max_evaluations - state["statistics"].sources_evaluated,
            0,
        )
        to_evaluate = merged.candidates_to_evaluate[:remaining]
        evaluation_input = SourceProcessingResult(
            request_id=state["plan"].request_id,
            candidates=to_evaluate,
            received_count=sum(len(item.provenance) for item in to_evaluate),
            duplicate_count=sum(len(item.provenance) - 1 for item in to_evaluate),
            kept_count=len(to_evaluate),
            rejected_count=0,
            warnings=processed.warnings,
        )
        stats = state["statistics"].model_copy(
            update={
                "candidates_processed": state["statistics"].candidates_processed
                + processed.kept_count,
                "duplicates_merged": state["statistics"].duplicates_merged
                + processed.duplicate_count
                + merged.duplicate_count,
            }
        )
        warnings = (*state["warnings"], *processed.warnings)
        if len(to_evaluate) < len(merged.candidates_to_evaluate):
            warnings = (*warnings, "Source evaluation budget exhausted for some candidates.")
        return {
            "candidates": merged.candidates,
            "current_processing": evaluation_input,
            "statistics": stats,
            "warnings": tuple(dict.fromkeys(warnings)),
            "progress": state["progress"].model_copy(
                update={"new_sources_in_iteration": merged.new_source_count}
            ),
        }

    def evaluate_candidates(state: DiscoveryState) -> DiscoveryStateUpdate:
        processed = state["current_processing"]
        if processed is None or not processed.candidates:
            return {}
        evaluated = source_evaluator.evaluate(processed, state["plan"])
        ranked = registry.merge_evaluations(state["evaluated_sources"], evaluated.sources)
        stats = state["statistics"].model_copy(
            update={
                "sources_evaluated": state["statistics"].sources_evaluated + evaluated.source_count,
                "model_evaluation_calls": state["statistics"].model_evaluation_calls
                + evaluated.model_call_count,
            }
        )
        return {
            "evaluated_sources": ranked,
            "current_evaluation": evaluated,
            "statistics": stats,
            "warnings": tuple(dict.fromkeys((*state["warnings"], *evaluated.warnings))),
            "errors": (*state["errors"], *evaluated.errors),
        }

    def evaluate_progress(state: DiscoveryState) -> DiscoveryStateUpdate:
        relevant = sum(item.priority.value != "low" for item in state["evaluated_sources"])
        new_sources = state["progress"].new_sources_in_iteration
        stagnant = state["statistics"].stagnant_iterations + (new_sources == 0)
        if new_sources:
            stagnant = 0
        gaps: list[str] = []
        if len(state["evaluated_sources"]) < state["budget"].target_sources:
            gaps.append("The target number of unique discovery sources has not been reached.")
        source_types = {
            item.candidate.classification.source_type for item in state["evaluated_sources"]
        }
        if state["evaluated_sources"] and len(source_types) < _MINIMUM_DIVERSE_SOURCE_TYPES:
            gaps.append("The discovered sources have limited technical-format diversity.")
        if not relevant:
            gaps.append("No sufficiently relevant source has been identified from metadata.")
        stats = state["statistics"].model_copy(update={"stagnant_iterations": stagnant})
        progress = DiscoveryProgress(
            unique_sources=len(state["evaluated_sources"]),
            relevant_sources=relevant,
            pending_queries=len(state["pending_queries"]),
            coverage_gaps=tuple(gaps),
            new_sources_in_iteration=new_sources,
        )
        return {"statistics": stats, "progress": progress, "coverage_gaps": tuple(gaps)}

    def decide(state: DiscoveryState) -> DiscoveryStateUpdate:
        decision = _decide(state, elapsed_seconds=monotonic() - state["started_monotonic"])
        _LOGGER.info(
            "Discovery decision iteration=%d queries=%d sources=%d action=%s",
            state["statistics"].iterations,
            state["statistics"].queries_executed,
            state["progress"].unique_sources,
            decision.action.value,
        )
        return {"decision": decision}

    def reformulate_queries(state: DiscoveryState) -> DiscoveryStateUpdate:
        if reformulator is None:
            return {
                "warnings": (*state["warnings"], "Query reformulation is unavailable."),
                "decision": DiscoveryDecision(
                    action=DiscoveryAction.COMPLETE,
                    reason="No pending queries and no reformulation model is configured.",
                    stop_reason=DiscoveryStopReason.NO_PENDING_QUERIES,
                ),
            }
        remaining = state["budget"].max_queries - state["statistics"].queries_executed
        try:
            result = reformulator.reformulate(
                state["plan"],
                state["executed_queries"],
                registry.discovered_sources(state["evaluated_sources"]),
                state["coverage_gaps"],
                max_queries=max(remaining, 0),
            )
            update = manager.from_reformulation(
                state["plan"],
                result,
                pending=state["pending_queries"],
                executed=state["executed_queries"],
                max_results=state["budget"].results_per_query,
            )
        except (InvalidQueryReformulationError, ModelProviderError, ValueError) as error:
            return {
                "warnings": (
                    *state["warnings"],
                    f"Query reformulation failed: {type(error).__name__}.",
                ),
                "decision": DiscoveryDecision(
                    action=DiscoveryAction.COMPLETE,
                    reason="No valid reformulated query was available.",
                    stop_reason=DiscoveryStopReason.NO_PENDING_QUERIES,
                ),
            }
        stats = state["statistics"].model_copy(
            update={"reformulations": state["statistics"].reformulations + 1}
        )
        if not update.pending:
            return {
                "statistics": stats,
                "coverage_gaps": tuple(
                    dict.fromkeys((*state["coverage_gaps"], *result.identified_gaps))
                ),
                "decision": DiscoveryDecision(
                    action=DiscoveryAction.COMPLETE,
                    reason="Reformulation produced no new deterministic query.",
                    stop_reason=DiscoveryStopReason.NO_PENDING_QUERIES,
                ),
            }
        return {
            "pending_queries": update.pending[:remaining],
            "statistics": stats,
            "coverage_gaps": tuple(
                dict.fromkeys((*state["coverage_gaps"], *result.identified_gaps))
            ),
            "decision": None,
        }

    def build_result(state: DiscoveryState) -> DiscoveryStateUpdate:
        decision = state["decision"]
        if decision is None or decision.stop_reason is None:
            msg = "terminal discovery state has no stop decision"
            raise ValueError(msg)
        sources = registry.discovered_sources(state["evaluated_sources"])
        errors = list(dict.fromkeys(state["errors"]))
        limitations = list(dict.fromkeys((*state["warnings"], *state["coverage_gaps"])))
        status = _result_status(sources, errors, decision)
        if status is DiscoveryStatus.PARTIAL and not errors:
            errors.append(
                f"Discovery stopped before full completion: {decision.stop_reason.value}."
            )
        result = DiscoveryResult(
            request_id=state["plan"].request_id,
            sources=sources,
            executed_queries=tuple(item.query for item in state["executed_queries"]),
            search_results=state["search_results"],
            status=status,
            warnings=tuple(dict.fromkeys(state["warnings"])),
            errors=tuple(errors),
            started_at=state["started_at"],
            completed_at=resolved_clock(),
            stop_reason=decision.stop_reason,
            statistics=state["statistics"],
            limitations=tuple(limitations),
        )
        return {"result": result}

    graph = StateGraph(DiscoveryState)
    graph.add_node("initialize_discovery", initialize)
    graph.add_node("select_pending_query", select_query)
    graph.add_node("execute_search", execute_search)
    graph.add_node("process_search_results", process_results)
    graph.add_node("evaluate_source_candidates", evaluate_candidates)
    graph.add_node("evaluate_discovery_progress", evaluate_progress)
    graph.add_node("decide_next_action", decide)
    graph.add_node("reformulate_queries", reformulate_queries)
    graph.add_node("build_discovery_result", build_result)
    graph.add_edge(START, "initialize_discovery")
    graph.add_edge("initialize_discovery", "select_pending_query")
    graph.add_edge("select_pending_query", "execute_search")
    graph.add_edge("execute_search", "process_search_results")
    graph.add_edge("process_search_results", "evaluate_source_candidates")
    graph.add_edge("evaluate_source_candidates", "evaluate_discovery_progress")
    graph.add_edge("evaluate_discovery_progress", "decide_next_action")
    graph.add_conditional_edges(
        "decide_next_action",
        route_decision,
        {
            "continue": "select_pending_query",
            "reformulate": "reformulate_queries",
            "complete": "build_discovery_result",
        },
    )
    graph.add_conditional_edges(
        "reformulate_queries",
        route_after_reformulation,
        {"continue": "select_pending_query", "complete": "build_discovery_result"},
    )
    graph.add_edge("build_discovery_result", END)
    # Discovery contains external calls but no interrupts. Keeping the child stateless avoids
    # serializing provider data into the parent's planning checkpoint namespace.
    return graph.compile(checkpointer=False)


def route_decision(state: DiscoveryState) -> DiscoveryRoute:
    """Map a validated decision to graph topology."""
    decision = state["decision"]
    if decision is None:
        msg = "discovery decision has not been computed"
        raise ValueError(msg)
    if decision.action is DiscoveryAction.CONTINUE:
        return "continue"
    if decision.action is DiscoveryAction.REFORMULATE:
        return "reformulate"
    return "complete"


def route_after_reformulation(state: DiscoveryState) -> Literal["continue", "complete"]:
    """Continue only when reformulation added at least one pending query."""
    return "continue" if state["decision"] is None and state["pending_queries"] else "complete"


def _decide(  # noqa: PLR0911 - ordered guard clauses document routing precedence
    state: DiscoveryState, *, elapsed_seconds: float
) -> DiscoveryDecision:
    """Select the next action using hard limits before heuristic progress."""
    budget = state["budget"]
    stats = state["statistics"]
    if state["critical_error"]:
        return DiscoveryDecision(
            action=DiscoveryAction.FAIL,
            reason="A critical boundary error prevents safe continuation.",
            stop_reason=DiscoveryStopReason.CRITICAL_ERROR,
        )
    exhausted = (
        stats.iterations >= budget.max_iterations
        or stats.queries_executed >= budget.max_queries
        or stats.provider_calls >= budget.max_provider_calls
        or stats.sources_evaluated >= budget.max_evaluations
        or elapsed_seconds >= budget.max_duration_seconds
    )
    if exhausted:
        return DiscoveryDecision(
            action=DiscoveryAction.PARTIAL,
            reason="At least one hard discovery budget was exhausted.",
            stop_reason=DiscoveryStopReason.BUDGET_EXHAUSTED,
        )
    if (
        state["progress"].unique_sources >= budget.target_sources
        and state["progress"].relevant_sources > 0
    ):
        return DiscoveryDecision(
            action=DiscoveryAction.COMPLETE,
            reason="The configured source-discovery objective was reached.",
            stop_reason=DiscoveryStopReason.OBJECTIVE_REACHED,
        )
    if stats.stagnant_iterations >= budget.max_stagnant_iterations:
        return DiscoveryDecision(
            action=DiscoveryAction.COMPLETE,
            reason="Discovery made no measurable progress within the configured limit.",
            stop_reason=DiscoveryStopReason.NO_PROGRESS,
        )
    if state["pending_queries"]:
        return DiscoveryDecision(
            action=DiscoveryAction.CONTINUE,
            reason="Validated pending queries remain within all budgets.",
        )
    if state["executed_queries"] and stats.reformulations < budget.max_reformulations:
        return DiscoveryDecision(
            action=DiscoveryAction.REFORMULATE,
            reason="Coverage gaps remain and the reformulation budget is available.",
        )
    return DiscoveryDecision(
        action=DiscoveryAction.COMPLETE,
        reason="No pending query remains and adaptation is unavailable or exhausted.",
        stop_reason=DiscoveryStopReason.NO_PENDING_QUERIES,
    )


def _result_status(
    sources: tuple[DiscoveredSource, ...],
    errors: list[str],
    decision: DiscoveryDecision,
) -> DiscoveryStatus:
    """Derive a contract-consistent terminal status from retained evidence."""
    if not sources:
        return (
            DiscoveryStatus.FAILED
            if errors or decision.action is DiscoveryAction.FAIL
            else DiscoveryStatus.NO_RESULTS
        )
    if errors or decision.action in {DiscoveryAction.PARTIAL, DiscoveryAction.FAIL}:
        return DiscoveryStatus.PARTIAL
    return DiscoveryStatus.COMPLETED


async def run_discovery_workflow(  # noqa: PLR0913 - explicit external boundaries
    plan: CollectionPlan,
    budget: DiscoveryBudget,
    search_provider: SearchProvider,
    source_processor: SourceProcessor,
    source_evaluator: SourceEvaluator,
    *,
    reformulator: QueryReformulator | None = None,
) -> DiscoveryResult:
    """Run one isolated discovery invocation and return its validated result."""
    graph = build_discovery_graph(
        search_provider,
        source_processor,
        source_evaluator,
        reformulator=reformulator,
    )
    output = await graph.ainvoke(initial_discovery_state(plan, budget))
    result = output["result"]
    if result is None:
        msg = "discovery workflow completed without a result"
        raise ValueError(msg)
    return cast("DiscoveryResult", result)
