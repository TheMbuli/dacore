"""Integration coverage from normalized search results through source evaluation."""

import json
from datetime import UTC, datetime
from uuid import UUID

from agentic_scraper.models.discovery import SearchResult
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.source_evaluation import EvaluationStatus
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.services.source_processing import SourceProcessor
from tests.fakes import FakeStructuredOutputModel

MAX_SCORE = 100


def test_processed_sources_flow_into_ranked_evaluation(plan_ready: PlanReady) -> None:
    """Real processing output should feed semantic ranking with provenance intact."""
    result = SearchResult(
        result_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        query_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        title="Lubumbashi public transport operators",
        url="https://data.gouv.cd/operators.csv?utm_source=search",
        description="Operator names and official websites.",
        rank=1,
        provider="test-search",
        published_at=datetime(2025, 1, 1, tzinfo=UTC),
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    processed = SourceProcessor().process((result,), plan_ready.plan)
    candidate = processed.candidates[0]
    response = json.dumps(
        {
            "assessments": [
                {
                    "source_id": str(candidate.source_id),
                    "relevance_score": 95,
                    "relevance_reason": "The metadata directly matches the objective.",
                    "coverage_score": 85,
                    "coverage_reason": "The table appears to contain multiple operators.",
                    "exploitability_score": 90,
                    "exploitability_reason": "CSV is an apparently structured format.",
                    "limitations": ["The source has not been fetched."],
                }
            ]
        }
    )

    evaluated = SourceEvaluator(
        FakeStructuredOutputModel((response,)),
        clock=lambda: datetime(2026, 1, 2, tzinfo=UTC),
    ).evaluate(processed, plan_ready.plan)

    assert evaluated.status is EvaluationStatus.COMPLETED
    assert evaluated.sources[0].rank == 1
    assert evaluated.sources[0].candidate.normalized_url == candidate.normalized_url
    assert evaluated.sources[0].candidate.provenance[0].result_id == result.result_id
    assert evaluated.sources[0].assessment is not None
    assert evaluated.sources[0].assessment.freshness_score == MAX_SCORE
