"""Typed persistence boundary for mission-scoped artifacts."""

from contextlib import AbstractContextManager
from typing import BinaryIO, Protocol
from uuid import UUID

from agentic_scraper.interfaces.content_reader import ContentReader
from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ContentProcessingResult,
    ProcessedContent,
)
from agentic_scraper.models.scraping import DocumentReference
from agentic_scraper.models.storage import StoredDocuments


class DocumentStoreError(OSError):
    """Sanitized storage failure compatible with ContentReader."""


class DocumentNotFoundError(DocumentStoreError):
    """No such acquisition or representation."""


class InvalidReferenceError(DocumentStoreError):
    """Malformed or inconsistent reference."""


class DocumentReadError(DocumentStoreError):
    """Storage unavailable during a read."""


class DocumentWriteError(DocumentStoreError):
    """A commit could not be acknowledged."""


class DocumentCorruptionError(DocumentReadError):
    """Committed bytes or metadata failed validation."""


class StorageLimitError(DocumentStoreError):
    """Insufficient capacity or a configured size limit was reached."""


class StoragePolicyError(DocumentStoreError):
    """Unauthorized scope or unsafe filesystem object."""


class DocumentConflictError(DocumentWriteError):
    """A different immutable version is already published."""


class ArtifactSource(Protocol):
    """Trusted streaming boundary for private fetcher output."""

    def stream(self, reference: DocumentReference) -> AbstractContextManager[BinaryIO]:
        """Open the correlated regular file without following links."""
        ...


class DocumentStore(ContentReader, Protocol):
    """Bind one authorized run at composition time and verify reads on every access."""

    async def save(
        self, request: ContentProcessingRequest, source: ArtifactSource
    ) -> StoredDocuments:
        """Promote a complete successful fetch from trusted staging."""
        ...

    async def save_processed(self, result: ContentProcessingResult) -> StoredDocuments:
        """Link a terminal processing receipt without replacing acquisition evidence."""
        ...

    async def get(self, reference: DocumentReference) -> bytes:
        """Return verified bytes or raise a DocumentStoreError."""
        ...

    async def load_processed(self, reference: DocumentReference) -> ProcessedContent:
        """Recover a verified representation with validated provenance."""
        ...

    async def exists(self, reference: DocumentReference) -> bool:
        """Return false only for absence and report corruption separately."""
        ...

    async def metadata(self, fetch_id: UUID) -> StoredDocuments:
        """Recover a verified manifest and its latest associations."""
        ...
