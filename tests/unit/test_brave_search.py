"""Tests for the Brave Search HTTP adapter without external access."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest

from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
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
from agentic_scraper.models.discovery import SearchQuery

QUERY_ID = UUID("12345678-1234-5678-1234-567812345678")
RETRIEVED_AT = datetime(2026, 1, 2, 10, 0, tzinfo=UTC)
API_KEY = "brave-test-secret"
TOTAL_RETRY_ATTEMPTS = 3
RATE_LIMIT_RECOVERY_CALLS = 2


def run[T](awaitable: Coroutine[Any, Any, T]) -> T:
    """Run one adapter coroutine without an async pytest plugin."""
    return asyncio.run(awaitable)


def make_query(**changes: object) -> SearchQuery:
    """Build a representative provider-neutral search query."""
    values: dict[str, object] = {
        "query_id": QUERY_ID,
        "query": "public transport operators",
        "language": "fr-CD",
        "excluded_domains": ("blocked.example",),
        "max_results": 5,
        **changes,
    }
    return SearchQuery.model_validate(values)


def successful_response(*, results: list[dict[str, object]] | None = None) -> httpx.Response:
    """Build a valid Brave web response."""
    resolved_results = (
        [
            {
                "title": "Licensed operators",
                "url": "https://transport.example.org/operators",
                "description": "A public list of transport operators.",
                "page_age": "2026-01-01T09:00:00Z",
                "ignored_provider_field": "ignored",
            }
        ]
        if results is None
        else results
    )
    return httpx.Response(200, json={"type": "search", "web": {"results": resolved_results}})


def error_response(status_code: int, code: str) -> httpx.Response:
    """Build a documented Brave error envelope."""
    return httpx.Response(
        status_code,
        json={"type": "ErrorResponse", "error": {"code": code, "status": status_code}},
    )


def make_provider(
    handler: httpx.MockTransport,
    *,
    max_retries: int = 0,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> tuple[BraveSearchProvider, httpx.AsyncClient]:
    """Build an adapter with an injected mock HTTP client."""
    client = httpx.AsyncClient(transport=handler)
    if sleep is None:
        provider = BraveSearchProvider(
            api_key=API_KEY,
            timeout_seconds=3,
            max_retries=max_retries,
            client=client,
            clock=lambda: RETRIEVED_AT,
        )
    else:
        provider = BraveSearchProvider(
            api_key=API_KEY,
            timeout_seconds=3,
            max_retries=max_retries,
            client=client,
            sleep=sleep,
            clock=lambda: RETRIEVED_AT,
        )
    return provider, client


def test_brave_provider_conforms_and_maps_request_and_response() -> None:
    """The adapter should implement the port and preserve normalized provenance."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == (
            "https://api.search.brave.com/res/v1/web/search"
        )
        assert request.headers["X-Subscription-Token"] == API_KEY
        assert request.headers["Accept"] == "application/json"
        assert request.headers["User-Agent"] == "agentic-scraper/0.1"
        assert request.url.params["q"] == ("public transport operators NOT site:blocked.example")
        assert request.url.params["count"] == "5"
        assert request.url.params["country"] == "ALL"
        assert request.url.params["search_lang"] == "fr"
        assert request.url.params["result_filter"] == "web"
        assert request.url.params["text_decorations"] == "false"
        assert API_KEY not in str(request.url)
        return successful_response()

    concrete, client = make_provider(httpx.MockTransport(handler))
    provider: SearchProvider = concrete
    try:
        results = run(provider.search(make_query()))
    finally:
        run(client.aclose())

    assert len(results) == 1
    assert results[0].query_id == QUERY_ID
    assert str(results[0].url) == "https://transport.example.org/operators"
    assert results[0].description == "A public list of transport operators."
    assert results[0].provider == "brave"
    assert results[0].rank == 1
    assert results[0].published_at == datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    assert results[0].retrieved_at == RETRIEVED_AT


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "search"},
        {"type": "search", "web": {"results": []}},
    ],
)
def test_brave_provider_returns_empty_tuple_for_valid_empty_response(
    payload: dict[str, object],
) -> None:
    """Absent and empty web containers should be successful empty searches."""
    provider, client = make_provider(
        httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
    )
    try:
        assert run(provider.search(make_query())) == ()
    finally:
        run(client.aclose())


def test_brave_provider_preserves_absent_optional_metadata() -> None:
    """The adapter must not invent unavailable snippets or publication dates."""
    response = successful_response(
        results=[{"title": "Minimal result", "url": "https://example.org/minimal"}]
    )
    provider, client = make_provider(httpx.MockTransport(lambda _request: response))
    try:
        result = run(provider.search(make_query()))[0]
    finally:
        run(client.aclose())

    assert result.description is None
    assert result.published_at is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"max_results": 21}, "at most 20"),
        ({"preferred_domains": ("example.org",)}, "preferred-domain"),
        ({"language": "eng"}, "two-letter"),
        ({"query": "word " * 76}, "length limit"),
    ],
)
def test_brave_provider_rejects_unrepresentable_queries_before_http(
    changes: dict[str, object],
    message: str,
) -> None:
    """Provider limitations should fail explicitly without consuming an API call."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return successful_response()

    provider, client = make_provider(httpx.MockTransport(handler))
    try:
        with pytest.raises(UnsupportedSearchQueryError, match=message):
            run(provider.search(make_query(**changes)))
    finally:
        run(client.aclose())

    assert calls == 0


def test_brave_provider_applies_geographic_scope_as_literal_query_data() -> None:
    """Free-text geography should constrain search without an unsafe country guess."""
    received_query = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal received_query
        received_query = request.url.params["q"]
        return successful_response()

    provider, client = make_provider(httpx.MockTransport(handler))
    try:
        run(provider.search(make_query(geographic_scope=('Central "Africa"',))))
    finally:
        run(client.aclose())

    assert '"Central  Africa "' in received_query


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not-json", headers={"Content-Type": "application/json"}),
        httpx.Response(200, text="{}", headers={"Content-Type": "text/plain"}),
        successful_response(results=[{"title": "Broken", "url": "ftp://example.org"}]),
        successful_response(results=[{"url": "https://example.org/missing-title"}]),
    ],
)
def test_brave_provider_rejects_invalid_response_atomically(response: httpx.Response) -> None:
    """One incompatible web result should reject the complete untrusted response."""
    provider, client = make_provider(httpx.MockTransport(lambda _request: response))
    try:
        with pytest.raises(SearchResponseError):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())


def test_brave_provider_omits_unrepresentable_optional_publication_date(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Timezone-free provider metadata should not become a fictional aware timestamp."""
    response = successful_response(
        results=[
            {
                "title": "Valid result",
                "url": "https://example.org/date",
                "page_age": "2025-04-12T14:22:41",
            }
        ]
    )
    provider, client = make_provider(httpx.MockTransport(lambda _request: response))
    try:
        with caplog.at_level(logging.WARNING):
            result = run(provider.search(make_query()))[0]
    finally:
        run(client.aclose())

    assert result.published_at is None
    assert "unrepresentable publication timestamp" in caplog.text


def test_brave_provider_rejects_oversized_response() -> None:
    """Declared responses above the safety limit should be rejected before parsing."""
    response = httpx.Response(
        200,
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "2000001"},
    )
    provider, client = make_provider(httpx.MockTransport(lambda _request: response))
    try:
        with pytest.raises(SearchResponseError, match="size limit"):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())


@pytest.mark.parametrize(
    ("status_code", "code", "error_type"),
    [
        (401, "SUBSCRIPTION_TOKEN_INVALID", SearchAuthenticationError),
        (403, "API_KEY_NOT_GRANTED", SearchAuthenticationError),
        (400, "VALIDATION_ERROR", UnsupportedSearchQueryError),
        (422, "VALIDATION_ERROR", UnsupportedSearchQueryError),
        (402, "CREDIT_EXHAUSTED", SearchRateLimitError),
        (429, "QUOTA_LIMITED", SearchRateLimitError),
        (503, "INTERNAL", SearchUnavailableError),
        (404, "NOT_FOUND", SearchProviderError),
    ],
)
def test_brave_provider_maps_http_errors_without_retries(
    status_code: int,
    code: str,
    error_type: type[SearchProviderError],
) -> None:
    """HTTP failures should cross the provider-independent exception boundary."""
    provider, client = make_provider(
        httpx.MockTransport(lambda _request: error_response(status_code, code))
    )
    try:
        with pytest.raises(error_type):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())


@pytest.mark.parametrize(
    ("transport_error", "error_type"),
    [
        (httpx.ReadTimeout("late"), SearchTimeoutError),
        (httpx.ConnectError("offline"), SearchUnavailableError),
    ],
)
def test_brave_provider_retries_transport_errors_to_configured_limit(
    transport_error: httpx.RequestError,
    error_type: type[SearchProviderError],
) -> None:
    """Transient transport failures should use bounded asynchronous retries."""
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise transport_error

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    provider, client = make_provider(
        httpx.MockTransport(handler), max_retries=2, sleep=record_sleep
    )
    try:
        with pytest.raises(error_type):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())

    assert calls == TOTAL_RETRY_ATTEMPTS
    assert delays == [0.5, 1.0]


def test_brave_provider_retries_rate_limit_using_reset_header() -> None:
    """Only temporary RATE_LIMITED responses should honor Brave reset timing."""
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            response = error_response(429, "RATE_LIMITED")
            response.headers["X-RateLimit-Reset"] = "2, 1000"
            return response
        return successful_response(results=[])

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    provider, client = make_provider(
        httpx.MockTransport(handler), max_retries=2, sleep=record_sleep
    )
    try:
        assert run(provider.search(make_query())) == ()
    finally:
        run(client.aclose())

    assert calls == RATE_LIMIT_RECOVERY_CALLS
    assert delays == [2.0]


def test_brave_provider_does_not_retry_quota_or_authentication_errors() -> None:
    """Permanent usage and credential failures must not multiply billable calls."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return error_response(429, "QUOTA_LIMITED")

    provider, client = make_provider(httpx.MockTransport(handler), max_retries=3)
    try:
        with pytest.raises(SearchRateLimitError):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())

    assert calls == 1


def test_brave_provider_retries_server_errors_and_caps_attempts() -> None:
    """Server failures should stop after the configured number of extra attempts."""
    calls = 0
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return error_response(503, "INTERNAL")

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    provider, client = make_provider(
        httpx.MockTransport(handler), max_retries=2, sleep=record_sleep
    )
    try:
        with pytest.raises(SearchUnavailableError):
            run(provider.search(make_query()))
    finally:
        run(client.aclose())

    assert calls == TOTAL_RETRY_ATTEMPTS
    assert delays == [0.5, 1.0]


def test_brave_provider_never_exposes_api_key_in_errors_or_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provider failures and observability must keep subscription tokens secret."""
    response = httpx.Response(500, text=API_KEY)
    provider, client = make_provider(httpx.MockTransport(lambda _request: response))
    try:
        with caplog.at_level(logging.INFO), pytest.raises(SearchUnavailableError) as caught:
            run(provider.search(make_query()))
    finally:
        run(client.aclose())

    assert API_KEY not in str(caught.value)
    assert API_KEY not in caplog.text
    assert "public transport operators" not in caplog.text


def test_brave_provider_serializes_concurrent_requests() -> None:
    """One adapter instance should avoid concurrent bursts against the provider."""
    active_requests = 0
    maximum_active_requests = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active_requests, maximum_active_requests
        active_requests += 1
        maximum_active_requests = max(maximum_active_requests, active_requests)
        await asyncio.sleep(0)
        active_requests -= 1
        return successful_response(results=[])

    provider, client = make_provider(httpx.MockTransport(handler))

    async def search_concurrently() -> None:
        await asyncio.gather(
            provider.search(make_query()),
            provider.search(make_query(query_id=UUID("22345678-1234-5678-1234-567812345678"))),
        )

    try:
        run(search_concurrently())
    finally:
        run(client.aclose())

    assert maximum_active_requests == 1


def test_brave_provider_closes_owned_client_but_not_injected_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The adapter should close only HTTP clients whose lifecycle it owns."""
    async_client_type = httpx.AsyncClient
    injected_client = async_client_type(
        transport=httpx.MockTransport(lambda _request: successful_response(results=[]))
    )
    injected_provider = BraveSearchProvider(
        api_key=API_KEY,
        timeout_seconds=3,
        max_retries=0,
        client=injected_client,
    )
    run(injected_provider.aclose())
    assert not injected_client.is_closed
    run(injected_client.aclose())

    owned_client = async_client_type(
        transport=httpx.MockTransport(lambda _request: successful_response(results=[]))
    )

    def client_factory(*, timeout: httpx.Timeout, follow_redirects: bool) -> httpx.AsyncClient:
        assert timeout
        assert follow_redirects is False
        return owned_client

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    async def use_owned_provider() -> None:
        async with BraveSearchProvider(
            api_key=API_KEY,
            timeout_seconds=3,
            max_retries=0,
        ) as provider:
            await provider.search(make_query())

    run(use_owned_provider())
    assert owned_client.is_closed


@pytest.mark.parametrize(
    ("api_key", "timeout_seconds", "max_retries", "message"),
    [
        (" ", 1, 0, "must not be blank"),
        (API_KEY, 0, 0, "must be positive"),
        (API_KEY, 1, 6, "between 0 and 5"),
    ],
)
def test_brave_provider_validates_constructor_configuration(
    api_key: str,
    timeout_seconds: float,
    max_retries: int,
    message: str,
) -> None:
    """Unsafe direct adapter configuration should fail before allocating a client."""
    with pytest.raises(ValueError, match=message):
        BraveSearchProvider(
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
