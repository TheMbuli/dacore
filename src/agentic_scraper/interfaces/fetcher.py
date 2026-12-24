"""Technology-neutral boundary for bounded resource retrieval."""

from typing import Protocol

from agentic_scraper.models.scraping import FetchRequest, FetchResult


class FetcherError(RuntimeError):
    """Report a sanitized technical failure preventing a trustworthy result."""


class Fetcher(Protocol):
    """Retrieve one authorized resource per call. The creator owns shared resources."""

    async def fetch(self, request: FetchRequest) -> FetchResult:
        """Preserve fetch_id, source_id and original URL from the validated request.

        Enforce access, DNS and redirect policy, TLS, deadline and byte limits.
        Return metadata and a confirmed stored reference on success. Represent
        operational failures with a sanitized ScrapingError and no content.
        Raise FetcherError for adapter faults. Release per-call resources and
        propagate task cancellation. See docs/fetcher.md for the full contract.
        """
        ...
