"""Integration tests from Brave response normalization through source processing."""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
from agentic_scraper.models.discovery import DiscoverySourceType, SearchQuery
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.source_processing import SourceTypeStatus
from agentic_scraper.services.source_processing import SourceProcessor

BRAVE_RESULT_COUNT = 2


@pytest.mark.integration
def test_brave_results_are_deduplicated_into_one_evaluation_candidate(
    plan_ready: PlanReady,
) -> None:
    """Representative Brave results should flow into deterministic source candidates."""
    query = SearchQuery(query="public transport datasets", language="en", max_results=5)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Transport dataset",
                            "url": "https://DATA.EXAMPLE.org:443/operators.csv?utm_source=search",
                            "description": "Download transport operator records.",
                        },
                        {
                            "title": "Transport operators CSV",
                            "url": "https://data.example.org/operators.csv",
                        },
                    ]
                }
            },
        )

    async def execute() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(
            api_key="integration-secret",
            timeout_seconds=2,
            max_retries=0,
            client=client,
            clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        )
        try:
            search_results = await provider.search(query)
        finally:
            await client.aclose()

        processed = SourceProcessor().process(search_results, plan_ready.plan)

        assert processed.received_count == BRAVE_RESULT_COUNT
        assert processed.kept_count == 1
        assert processed.duplicate_count == 1
        candidate = processed.candidates[0]
        assert str(candidate.normalized_url) == "https://data.example.org/operators.csv"
        assert candidate.classification.source_type is DiscoverySourceType.CSV_FILE
        assert candidate.classification.status is SourceTypeStatus.INFERRED
        assert len(candidate.provenance) == BRAVE_RESULT_COUNT
        assert {entry.provider for entry in candidate.provenance} == {"brave"}
        assert {entry.query_id for entry in candidate.provenance} == {query.query_id}

    asyncio.run(execute())
