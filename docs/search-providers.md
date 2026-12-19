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

No concrete search adapter is implemented in the current phase.
