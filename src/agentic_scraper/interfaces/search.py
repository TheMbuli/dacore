"""Provider-neutral port for web search services."""

from typing import Protocol

from agentic_scraper.models.discovery import SearchQuery, SearchResult


class SearchProviderError(RuntimeError):
    """Base error raised by a search provider adapter."""


class SearchUnavailableError(SearchProviderError):
    """Raised when the search service cannot be reached or serve a request."""


class SearchTimeoutError(SearchProviderError):
    """Raised when a search exceeds the configured deadline."""


class SearchAuthenticationError(SearchProviderError):
    """Raised when the search service rejects configured credentials."""


class SearchRateLimitError(SearchProviderError):
    """Raised when the search service refuses a request because of a usage limit."""


class SearchResponseError(SearchProviderError):
    """Raised when a provider response cannot be normalized safely."""


class UnsupportedSearchQueryError(SearchProviderError):
    """Raised when an adapter cannot represent a valid provider-neutral query."""


class SearchProvider(Protocol):
    """Asynchronous capability implemented by search service adapters."""

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Return normalized, query-correlated results in provider rank order.

        A successful search with no matches returns an empty tuple. Implementations must
        translate service failures to ``SearchProviderError`` subclasses, validate untrusted
        provider responses, preserve the input ``query_id`` on every result, and return no more
        than ``query.max_results`` entries.
        """
        ...
