"""Tests for deterministic discovery query lifecycle management."""

from agentic_scraper.models.discovery import (
    QueryReformulationResult,
    ReformulatedQuery,
)
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.services.query_management import QueryManager

_EXPECTED_UNIQUE_QUERIES = 2
_MAX_RESULTS = 7


def test_query_manager_initializes_and_deduplicates_plan_queries(plan_ready: PlanReady) -> None:
    """Exact duplicate plan queries should be collapsed without fuzzy matching."""
    plan = plan_ready.plan.model_copy(
        update={
            "search_strategy": plan_ready.plan.search_strategy.model_copy(
                update={
                    "queries": (
                        "Lubumbashi public transport operators",
                        "  lubumbashi PUBLIC transport operators ",
                        "Lubumbashi public transport companies",
                    )
                }
            )
        }
    )
    update = QueryManager().initialize(plan, max_results=_MAX_RESULTS)

    assert update.added_count == _EXPECTED_UNIQUE_QUERIES
    assert update.duplicate_count == 1
    assert update.pending[0].query.max_results == _MAX_RESULTS
    assert update.pending[0].query.language == "en"
    assert update.pending[0].query.geographic_scope == plan.search_strategy.geographic_scope


def test_query_manager_preserves_semantic_constraints_on_reformulation(
    plan_ready: PlanReady,
) -> None:
    """Model proposals may add text and language but cannot replace plan constraints."""
    manager = QueryManager()
    initialized = manager.initialize(plan_ready.plan, max_results=5)
    current, pending = manager.select(initialized.pending)
    assert current is not None
    result = QueryReformulationResult(
        queries=(
            ReformulatedQuery(
                query="catalogue de transport public Lubumbashi",
                language="fr",
                rationale="Explore French-language catalogues.",
            ),
        ),
        identified_gaps=("French catalogues are underrepresented.",),
        summary="One complementary query.",
    )

    update = manager.from_reformulation(
        plan_ready.plan,
        result,
        pending=pending,
        executed=(current,),
        max_results=4,
    )

    proposed = update.pending[0]
    assert proposed.query.language == "fr"
    assert proposed.query.excluded_domains == (
        plan_ready.plan.collection_constraints.user.excluded_domains
    )
    assert proposed.query.geographic_scope == plan_ready.plan.search_strategy.geographic_scope
    assert proposed.parent_query_ids == (current.query.query_id,)


def test_query_manager_warns_and_omits_invalid_plan_language(plan_ready: PlanReady) -> None:
    """A planning language outside the search contract should not crash discovery."""
    plan = plan_ready.plan.model_copy(
        update={
            "search_strategy": plan_ready.plan.search_strategy.model_copy(
                update={"languages": ("not a language",)}
            )
        }
    )

    update = QueryManager().initialize(plan, max_results=3)

    assert update.pending[0].query.language is None
    assert "invalid search language" in update.warnings[0]


def test_query_manager_selects_empty_queue() -> None:
    """Selecting an empty queue should be explicit and stable."""
    assert QueryManager.select(()) == (None, ())
