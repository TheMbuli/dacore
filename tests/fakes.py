"""Deterministic test doubles for external service ports."""

from collections.abc import Mapping

from agentic_scraper.interfaces.search import SearchProviderError, SearchResponseError
from agentic_scraper.models.discovery import SearchQuery, SearchResult


class FakeSearchProvider:
    """Return configured search outcomes and record every received query."""

    def __init__(
        self,
        *,
        results: tuple[SearchResult, ...] = (),
        error: SearchProviderError | None = None,
    ) -> None:
        """Configure one deterministic outcome for every search call."""
        if results and error is not None:
            msg = "a fake search provider cannot return results and raise an error"
            raise ValueError(msg)
        self._results = results
        self._error = error
        self._received_queries: list[SearchQuery] = []

    @property
    def received_queries(self) -> tuple[SearchQuery, ...]:
        """Expose received queries as an immutable assertion value."""
        return tuple(self._received_queries)

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Record a query, then return or raise the configured outcome."""
        self._received_queries.append(query)
        if self._error is not None:
            raise self._error
        if len(self._results) > query.max_results:
            msg = "fake results exceed query.max_results"
            raise SearchResponseError(msg)
        if any(result.query_id != query.query_id for result in self._results):
            msg = "fake result query_id does not match the received query"
            raise SearchResponseError(msg)
        return self._results


class FakeStructuredOutputModel:
    """Return configured model outcomes and retain sanitized request arguments for assertions."""

    def __init__(self, outcomes: tuple[str | Exception, ...]) -> None:
        """Configure one raw JSON response or provider exception per expected call."""
        self._outcomes = outcomes
        self.requests: list[tuple[str, str, Mapping[str, object]]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Mapping[str, object],
    ) -> str:
        """Record arguments and return the next configured outcome."""
        call_index = len(self.requests)
        self.requests.append((system_prompt, user_prompt, json_schema))
        if call_index >= len(self._outcomes):
            msg = "fake structured-output model received an unexpected call"
            raise RuntimeError(msg)
        outcome = self._outcomes[call_index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
