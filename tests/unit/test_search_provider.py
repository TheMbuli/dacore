"""Tests for the provider-neutral search port and its test double."""

import asyncio
from datetime import UTC, datetime
from uuid import UUID

import pytest

from agentic_scraper.interfaces.search import (
    SearchAuthenticationError,
    SearchProvider,
    SearchProviderError,
    SearchRateLimitError,
    SearchResponseError,
    SearchTimeoutError,
    SearchUnavailableError,
    UnsupportedSearchQueryError,
)
from agentic_scraper.models.discovery import SearchQuery, SearchResult
from tests.fakes import FakeSearchProvider

QUERY_ID = UUID("12345678-1234-5678-1234-567812345678")
OTHER_QUERY_ID = UUID("22345678-1234-5678-1234-567812345678")
RESULT_ID = UUID("32345678-1234-5678-1234-567812345678")
RETRIEVED_AT = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def make_query(*, query_id: UUID = QUERY_ID, max_results: int = 10) -> SearchQuery:
    """Build a deterministic valid search query."""
    return SearchQuery(
        query_id=query_id,
        query="Lubumbashi public transport operators",
        language="en",
        max_results=max_results,
    )


def make_result(*, query_id: UUID = QUERY_ID, rank: int = 1) -> SearchResult:
    """Build a deterministic normalized search result."""
    return SearchResult(
        result_id=RESULT_ID,
        query_id=query_id,
        title="Transport operators",
        url=f"https://example.org/results/{rank}",
        rank=rank,
        provider="fake-search",
        retrieved_at=RETRIEVED_AT,
    )


async def search_through_port(
    provider: SearchProvider, query: SearchQuery
) -> tuple[SearchResult, ...]:
    """Exercise structural conformance through the production port type."""
    return await provider.search(query)


def run_search(provider: SearchProvider, query: SearchQuery) -> tuple[SearchResult, ...]:
    """Run one asynchronous provider call without an async pytest dependency."""
    return asyncio.run(search_through_port(provider, query))


def test_fake_search_provider_conforms_and_records_valid_query() -> None:
    """The fake should be assignable to the port and retain the exact domain query."""
    query = make_query()
    result = make_result()
    provider: SearchProvider = FakeSearchProvider(results=(result,))

    returned = run_search(provider, query)

    assert returned == (result,)
    assert isinstance(provider, FakeSearchProvider)
    assert provider.received_queries == (query,)


def test_fake_search_provider_returns_empty_tuple_for_successful_no_results() -> None:
    """No matches should remain distinct from technical failure."""
    provider = FakeSearchProvider()

    returned = run_search(provider, make_query())

    assert returned == ()


@pytest.mark.parametrize(
    "error",
    [
        SearchUnavailableError("unavailable"),
        SearchTimeoutError("timed out"),
        SearchAuthenticationError("unauthorized"),
        SearchRateLimitError("rate limited"),
        SearchResponseError("invalid response"),
        UnsupportedSearchQueryError("unsupported query"),
    ],
)
def test_fake_search_provider_simulates_common_errors(error: SearchProviderError) -> None:
    """Every common failure should cross the same provider-independent boundary."""
    query = make_query()
    provider = FakeSearchProvider(error=error)

    with pytest.raises(type(error), match=str(error)):
        run_search(provider, query)

    assert provider.received_queries == (query,)


def test_multiple_fake_implementations_are_interchangeable() -> None:
    """Callers should consume providers only through the shared port."""
    query = make_query()
    providers: tuple[SearchProvider, ...] = (
        FakeSearchProvider(results=(make_result(),)),
        FakeSearchProvider(),
    )

    returned = tuple(run_search(provider, query) for provider in providers)

    assert returned == ((make_result(),), ())


def test_fake_rejects_incompatible_outcome_configuration() -> None:
    """A deterministic fake outcome cannot be both success and failure."""
    with pytest.raises(ValueError, match="cannot return results and raise"):
        FakeSearchProvider(
            results=(make_result(),),
            error=SearchUnavailableError("offline"),
        )


def test_fake_enforces_query_correlation_and_result_limit() -> None:
    """The fake should uphold the same guarantees required from real adapters."""
    mismatched = FakeSearchProvider(results=(make_result(query_id=OTHER_QUERY_ID),))
    excessive = FakeSearchProvider(results=(make_result(), make_result(rank=2)))

    with pytest.raises(SearchResponseError, match="query_id"):
        run_search(mismatched, make_query())
    with pytest.raises(SearchResponseError, match="max_results"):
        run_search(excessive, make_query(max_results=1))
