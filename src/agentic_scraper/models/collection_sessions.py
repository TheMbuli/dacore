"""Provider-independent contracts for durable collection sessions."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from agentic_scraper.models.common import ContractModel, NonEmptyText
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.scraping import (
    DocumentReference,
    ScrapingError,
    ScrapingStatistics,
)


class CollectionStatus(StrEnum):
    """Business lifecycle of a collection, independent from LangGraph node state."""

    CREATED = "created"
    PLANNING = "planning"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    DISCOVERING = "discovering"
    SCRAPING = "scraping"
    COMPLETED = "completed"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class CollectionSessionFilter(ContractModel):
    """Bounded query options for session history."""

    status: CollectionStatus | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class CollectionSession(ContractModel):
    """Durable metadata for one collection; document bytes remain in Document Storage."""

    session_id: UUID = Field(default_factory=uuid4)
    request: DatasetRequest
    status: CollectionStatus = CollectionStatus.CREATED
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    workflow_thread_id: str | None = None
    plan_reference: NonEmptyText | None = None
    discovery_result_reference: NonEmptyText | None = None
    scraping_result_reference: NonEmptyText | None = None
    document_references: tuple[DocumentReference, ...] = ()
    statistics: ScrapingStatistics | None = None
    errors: tuple[ScrapingError, ...] = ()
    version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_dates(self) -> "CollectionSession":
        """Keep timestamps ordered and terminal timestamps meaningful."""
        if self.updated_at < self.created_at:
            msg = "updated_at must not precede created_at"
            raise ValueError(msg)
        if self.started_at is not None and self.started_at < self.created_at:
            msg = "started_at must not precede created_at"
            raise ValueError(msg)
        if self.completed_at is not None:
            if self.started_at is not None and self.completed_at < self.started_at:
                msg = "completed_at must not precede started_at"
                raise ValueError(msg)
            if self.completed_at > self.updated_at:
                msg = "completed_at must not follow updated_at"
                raise ValueError(msg)
        return self
