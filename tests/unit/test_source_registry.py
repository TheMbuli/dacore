"""Tests for cross-iteration source retention and ranking."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from agentic_scraper.models.discovery import SearchResult
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.services.source_processing import SourceProcessor
from agentic_scraper.services.source_registry import SourceRegistry

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_EXPECTED_PROVENANCE_COUNT = 2


def _result(query_id: UUID, url: str, *, rank: int = 1) -> SearchResult:
    return SearchResult(
        query_id=query_id,
        title=f"Source {rank}",
        url=url,
        description="Structured public transport data.",
        rank=rank,
        provider="fake",
        retrieved_at=_NOW,
    )


def test_registry_merges_occurrences_and_replaces_evaluation(plan_ready: PlanReady) -> None:
    """A later occurrence should enrich provenance without duplicating the source."""
    processor = SourceProcessor()
    registry = SourceRegistry()
    first = processor.process(
        (_result(uuid4(), "https://data.example.org/operators.csv"),),
        plan_ready.plan,
    )
    initial = registry.merge_candidates((), first.candidates, max_candidates=10)
    second = processor.process(
        (_result(uuid4(), "https://DATA.example.org/operators.csv?utm_source=test"),),
        plan_ready.plan,
    )
    enriched = registry.merge_candidates(initial.candidates, second.candidates, max_candidates=10)

    assert initial.new_source_count == 1
    assert enriched.new_source_count == 0
    assert enriched.duplicate_count == 1
    assert len(enriched.candidates) == 1
    assert len(enriched.candidates[0].provenance) == _EXPECTED_PROVENANCE_COUNT
    assert enriched.candidates_to_evaluate == enriched.candidates

    evaluation_input = first.model_copy(update={"candidates": initial.candidates})
    evaluated = SourceEvaluator(clock=lambda: _NOW).evaluate(
        evaluation_input,
        plan_ready.plan,
    )
    ranked = registry.merge_evaluations((), evaluated.sources)
    discovered = registry.discovered_sources(ranked)

    assert ranked[0].rank == 1
    assert discovered[0].canonical_url == initial.candidates[0].normalized_url
    assert discovered[0].search_result_ids == (initial.candidates[0].provenance[0].result_id,)


def test_registry_enforces_candidate_limit_and_ignores_known_occurrence(
    plan_ready: PlanReady,
) -> None:
    """Registry capacity should be hard and repeated result IDs should not trigger evaluation."""
    processed = SourceProcessor().process(
        (
            _result(uuid4(), "https://one.example.org/data.csv", rank=1),
            _result(uuid4(), "https://two.example.org/data.csv", rank=2),
        ),
        plan_ready.plan,
    )
    registry = SourceRegistry()
    update = registry.merge_candidates((), processed.candidates, max_candidates=1)
    repeated = registry.merge_candidates(
        update.candidates, (update.candidates[0],), max_candidates=1
    )

    assert len(update.candidates) == 1
    assert repeated.candidates_to_evaluate == ()
    assert repeated.duplicate_count == 1
