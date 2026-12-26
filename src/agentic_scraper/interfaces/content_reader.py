"""Bounded evidence input for the offline content processor."""

from typing import Protocol

from agentic_scraper.models.scraping import DocumentReference


class ContentReader(Protocol):
    """Resolve a trusted key to at most limit plus one bytes."""

    def read(self, reference: DocumentReference, limit: int) -> bytes:
        """Return original bytes unchanged or raise OSError."""
        ...
