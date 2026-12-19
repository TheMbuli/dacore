"""Integration tests across Brave configuration, HTTP adapter, and domain contracts."""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from agentic_scraper.core.config import Settings
from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
from agentic_scraper.models.discovery import SearchQuery


@pytest.mark.integration
def test_configured_brave_provider_returns_domain_results_without_network() -> None:
    """Typed settings should compose with the adapter and normalized result contract."""
    settings = Settings.model_validate(
        {
            "brave_search_api_key": "integration-secret",
            "brave_search_timeout_seconds": 4,
            "brave_search_max_retries": 1,
        }
    )
    query = SearchQuery(query="African open data portals", language="en", max_results=3)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Subscription-Token"] == "integration-secret"
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Open data portal",
                            "url": "https://data.example.org/",
                        }
                    ]
                }
            },
        )

    async def run_search() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api_key = settings.brave_search_api_key
        assert api_key is not None
        provider = BraveSearchProvider(
            api_key=api_key.get_secret_value(),
            timeout_seconds=settings.brave_search_timeout_seconds,
            max_retries=settings.brave_search_max_retries,
            client=client,
            clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        )
        try:
            results = await provider.search(query)
        finally:
            await client.aclose()

        assert len(results) == 1
        assert results[0].query_id == query.query_id
        assert results[0].provider == "brave"

    asyncio.run(run_search())
