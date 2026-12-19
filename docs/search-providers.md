# Search provider port

## Architectural role

`SearchProvider` is the outbound port through which a future Discovery Agent will request web
searches. It keeps application logic independent from Brave Search, Tavily, Exa, or any other
service. The boundary has three distinct parts:

```text
Domain contracts              Application port                Future adapters
SearchQuery/SearchResult ---> SearchProvider.search() <--- Brave/Tavily/Exa implementations
                                      |
                                      v
                             SearchProviderError
```

- Data contracts define validated provider-neutral values.
- The interface defines the capability required by application logic.
- Adapters will perform HTTP calls, translate provider payloads, and map provider failures.

The port has no HTTP, LLM, evaluation, query-rewriting, scraping, or LangGraph dependency.

## Search contract

```python
class SearchProvider(Protocol):
    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]: ...
```

The operation is asynchronous because real implementations will perform external I/O. It accepts
one validated `SearchQuery` and returns immutable normalized results in provider rank order. Every
result must retain the input `query_id`, and an implementation must return no more than
`query.max_results` entries.

An empty tuple is a successful search with no matches. It must not be represented by an exception.
Conversely, a technical failure raises a `SearchProviderError` subtype and must not be converted to
an empty result.

## Common errors

Adapters translate SDK, HTTP, transport, and payload errors into the smallest applicable common
type:

| Error | Meaning |
| --- | --- |
| `SearchUnavailableError` | The service cannot be reached or serve the request |
| `SearchTimeoutError` | The configured deadline was exceeded |
| `SearchAuthenticationError` | Credentials were rejected |
| `SearchRateLimitError` | A provider usage or request limit was reached |
| `SearchResponseError` | The response cannot be safely normalized or validated |
| `UnsupportedSearchQueryError` | A valid neutral query cannot be represented by the adapter |

All inherit from `SearchProviderError`, allowing callers to handle either a specific recovery case
or the complete external-search failure boundary. Exceptions must not include credentials, raw
authorization headers, or sensitive response bodies.

## Dependency injection and testing

A future Discovery Agent should receive the port through its constructor rather than instantiate
an adapter:

```python
class DiscoveryAgent:
    def __init__(self, search_provider: SearchProvider) -> None:
        self._search_provider = search_provider
```

`tests.fakes.FakeSearchProvider` provides deterministic results, empty successes, configured
common errors, and received-query recording. It performs no network access. Because the protocol
uses structural typing, the fake and future adapters need no inheritance from a framework base
class; Mypy verifies that their method signatures satisfy the port.

## Implementing an adapter

A new provider adapter should:

1. Accept configuration and an optional HTTP client through explicit constructor arguments.
2. Translate `SearchQuery` fields only where the provider supports them. Raise
   `UnsupportedSearchQueryError` when silently dropping a requirement would change semantics.
3. Apply timeouts, rate and concurrency limits, bounded response sizes, and the controls in
   [the security baseline](security.md).
4. Treat the response as untrusted, validate its structure, and build `SearchResult` values without
   inventing unavailable optional metadata.
5. Preserve `query_id`, provider name, rank, retrieval time, and at most `max_results` entries.
6. Translate provider-specific failures into the common exceptions above.
7. Add deterministic adapter tests with a mock transport; standard tests must never contact the
   real service.

## Brave Search adapter

`BraveSearchProvider` is the first concrete adapter. It calls the fixed HTTPS Web Search endpoint
and never visits URLs returned in search results. Create a key in the
[Brave Search API dashboard](https://api-dashboard.search.brave.com/), grant it access only to Web
Search, and store it in the local environment:

```dotenv
AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY=replace-with-a-local-secret
AGENTIC_SCRAPER_BRAVE_SEARCH_TIMEOUT_SECONDS=10
AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES=2
```

Do not commit `.env`, print the key, or pass it through workflow state. The key is represented by
`SecretStr` in `Settings` and sent only in `X-Subscription-Token` to Brave's fixed endpoint.

The adapter can be composed explicitly until a future Discovery Agent owns this dependency:

```python
import asyncio

from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
from agentic_scraper.models.discovery import SearchQuery


async def main() -> None:
    settings = get_settings()
    api_key = settings.brave_search_api_key
    if api_key is None:
        raise RuntimeError("Brave Search is not configured")

    async with BraveSearchProvider(
        api_key=api_key.get_secret_value(),
        timeout_seconds=settings.brave_search_timeout_seconds,
        max_retries=settings.brave_search_max_retries,
    ) as provider:
        results = await provider.search(
            SearchQuery(query="African open data portals", language="en", max_results=10)
        )
        print(len(results))


asyncio.run(main())
```

### Request mapping and limitations

| `SearchQuery` value | Brave representation |
| --- | --- |
| `query` | `q`, with validated exclusion operators appended |
| `max_results` | `count`, limited to 1–20 |
| `language` | Primary two-letter subtag as `search_lang` |
| no geographic constraint | Explicit `country=ALL` to avoid Brave's US default |
| `excluded_domains` | `NOT site:<domain>` search operators |
| `geographic_scope` | Rejected because free text cannot safely become an ISO country |
| `preferred_domains` | Rejected because Brave's standard filter changes preference into restriction |

The adapter requests only `web` results and disables text decorations. Brave's domain operators
are experimental, so their behavior may evolve. A query is rejected before HTTP when it exceeds
Brave's 600-character or 75-word limit, requests more than 20 results, or contains a constraint
that cannot be represented faithfully.

Successful responses are validated atomically. `title`, `url`, `description`, and timezone-aware
`page_age` values map to the corresponding `SearchResult` fields; rank is assigned from response
order, provider is `brave`, and retrieval time is recorded locally. Missing optional metadata
remains `None`. Brave sometimes returns `page_age` without timezone information; those values are
logged as unrepresentable and omitted rather than assigned a fictional timezone. A malformed
required field rejects the complete response with `SearchResponseError`; results are never silently
discarded.

### Errors, retries, and lifecycle

Authentication and access failures, query validation, rate or quota limits, timeouts, connection
failures, server failures, malformed JSON, invalid content types, oversized responses, and schema
failures map to the common search exceptions. Responses, queries, and API keys are not logged.

Retries are limited to timeouts, connection failures, HTTP 5xx, and Brave's temporary
`RATE_LIMITED` code. `QUOTA_LIMITED`, authentication failures, and invalid requests are never
retried. Rate retries use `X-RateLimit-Reset`; all waits use bounded exponential backoff, and every
attempt is an additional API call. One adapter instance serializes its outgoing requests to avoid
concurrent bursts. An injected `httpx.AsyncClient` remains caller-owned. Otherwise, use the adapter
as an async context manager or call `aclose()`.

All standard tests use `httpx.MockTransport`:

```bash
uv run pytest tests/unit/test_brave_search.py tests/integration/test_brave_search_provider.py
```

No real Brave API call is part of the standard test suite.
