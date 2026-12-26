"""Session-scoped acquisition manifests and storage policy."""

from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import NonNegativeInt, PositiveInt, model_validator

from agentic_scraper.models.common import ContractModel
from agentic_scraper.models.content import (
    ContentProcessingRequest,
    DetectedContentType,
    ProcessingStatus,
)
from agentic_scraper.models.scraping import (
    ChecksumAlgorithm,
    DocumentReference,
    FetchMethod,
    FetchStatus,
)


class StoragePolicy(ContractModel):
    """Deployment limits in bytes including published metadata."""

    root: Path = Path("data/storage")
    max_document_bytes: PositiveInt = 16000000
    max_run_bytes: PositiveInt = 500000000
    max_total_bytes: PositiveInt = 2000000000
    reserve_bytes: NonNegativeInt = 100000000


class StoredDocuments(ContractModel):
    """Correlated receipt suitable for restarting a mission without content in state."""

    version: Literal[1] = 1
    run_id: UUID
    request: ContentProcessingRequest
    processing_status: ProcessingStatus | None = None
    prepared: DocumentReference | None = None
    document_id: UUID | None = None
    detection: DetectedContentType | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def raw(self) -> DocumentReference:
        """Identify the HTTP body, including the original behind a browser snapshot."""
        fetch = self.request.fetch
        ref = fetch.initial_content_reference or fetch.content_reference
        if not ref:
            msg = "missing raw evidence"
            raise ValueError(msg)
        return ref

    @property
    def rendered(self) -> DocumentReference | None:
        """Return a distinct browser representation when present."""
        fetch = self.request.fetch
        return fetch.content_reference if fetch.initial_content_reference else None

    def artifacts(self) -> dict[str, DocumentReference]:
        """List stored representations in stable order."""
        items = {"raw": self.raw}
        if self.rendered:
            items["rendered"] = self.rendered
        if self.prepared:
            items["processed"] = self.prepared
        return items

    @model_validator(mode="after")
    def validate_links(self) -> "StoredDocuments":
        """Only publish complete, internally correlated references."""
        fetch = self.request.fetch
        ready = self.processing_status in {ProcessingStatus.SUCCESS, ProcessingStatus.PARTIAL}
        if (
            fetch.status != FetchStatus.SUCCEEDED
            or (fetch.fetch_method == FetchMethod.BROWSER and not fetch.initial_content_reference)
            or bool(self.prepared) != ready
            or bool(self.document_id) != ready
            or (ready and not self.detection)
            or bool(self.errors) != (self.processing_status is not None and not ready)
        ):
            msg = "invalid artifact outcome"
            raise ValueError(msg)
        for role, ref in self.artifacts().items():
            if (
                ref.checksum_algorithm != ChecksumAlgorithm.SHA256
                or ref.storage_key != f"runs/{self.run_id.hex}/{fetch.fetch_id.hex}/{role}"
            ):
                msg = "inconsistent artifact identity"
                raise ValueError(msg)
        return self
