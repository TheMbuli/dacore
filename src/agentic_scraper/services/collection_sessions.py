"""Application service enforcing collection session lifecycle transitions."""

from builtins import list as builtins_list
from datetime import UTC, datetime
from uuid import UUID

from agentic_scraper.interfaces.session_repository import (
    SessionNotFoundError,
    SessionRepository,
)
from agentic_scraper.models.collection_sessions import (
    CollectionSession,
    CollectionSessionFilter,
    CollectionStatus,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.scraping import ScrapingError, ScrapingResult

_TERMINAL = {
    CollectionStatus.COMPLETED,
    CollectionStatus.PARTIAL_SUCCESS,
    CollectionStatus.FAILED,
    CollectionStatus.CANCELLED,
    CollectionStatus.INTERRUPTED,
}
_TRANSITIONS: dict[CollectionStatus, frozenset[CollectionStatus]] = {
    CollectionStatus.CREATED: frozenset({CollectionStatus.PLANNING, CollectionStatus.CANCELLED}),
    CollectionStatus.PLANNING: frozenset(
        {
            CollectionStatus.AWAITING_CLARIFICATION,
            CollectionStatus.DISCOVERING,
            CollectionStatus.FAILED,
            CollectionStatus.CANCELLED,
            CollectionStatus.INTERRUPTED,
        }
    ),
    CollectionStatus.AWAITING_CLARIFICATION: frozenset(
        {
            CollectionStatus.PLANNING,
            CollectionStatus.CANCELLED,
            CollectionStatus.FAILED,
            CollectionStatus.INTERRUPTED,
        }
    ),
    CollectionStatus.DISCOVERING: frozenset(
        {
            CollectionStatus.SCRAPING,
            CollectionStatus.PARTIAL_SUCCESS,
            CollectionStatus.FAILED,
            CollectionStatus.CANCELLED,
            CollectionStatus.INTERRUPTED,
        }
    ),
    CollectionStatus.SCRAPING: frozenset(
        {
            CollectionStatus.COMPLETED,
            CollectionStatus.PARTIAL_SUCCESS,
            CollectionStatus.FAILED,
            CollectionStatus.CANCELLED,
            CollectionStatus.INTERRUPTED,
        }
    ),
    **{status: frozenset() for status in _TERMINAL},
}


class InvalidCollectionTransitionError(ValueError):
    """Raised when a business lifecycle transition is not allowed."""


class CollectionSessionService:
    """Manage durable session metadata without orchestrating collection work."""

    def __init__(self, repository: SessionRepository) -> None:
        """Bind a persistence port."""
        self.repository = repository

    async def create(
        self, request: DatasetRequest, *, workflow_thread_id: str | None = None
    ) -> CollectionSession:
        """Create a session in the CREATED state."""
        now = datetime.now(UTC)
        return await self.repository.create(
            CollectionSession(
                request=request,
                created_at=now,
                updated_at=now,
                workflow_thread_id=workflow_thread_id,
            )
        )

    async def get(self, session_id: UUID) -> CollectionSession:
        """Retrieve a session or raise a stable domain error."""
        session = await self.repository.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"unknown collection session: {session_id}")
        return session

    async def list(self, filters: CollectionSessionFilter) -> list[CollectionSession]:
        """Return bounded session history."""
        return await self.repository.list(filters)

    async def history(self, session_id: UUID) -> builtins_list[CollectionSession]:
        """Return immutable committed versions for one session."""
        await self.get(session_id)
        return await self.repository.history(session_id)

    async def transition(
        self,
        session_id: UUID,
        status: CollectionStatus,
        *,
        errors: tuple[ScrapingError, ...] | None = None,
    ) -> CollectionSession:
        """Validate and persist one lifecycle transition."""
        session = await self.get(session_id)
        if status is session.status:
            return session
        if status not in _TRANSITIONS[session.status]:
            msg = f"invalid collection transition: {session.status} -> {status}"
            raise InvalidCollectionTransitionError(msg)
        now = datetime.now(UTC)
        updates: dict[str, object] = {
            "status": status,
            "updated_at": now,
            "version": session.version + 1,
        }
        if session.started_at is None and status is not CollectionStatus.CREATED:
            updates["started_at"] = now
        if status in _TERMINAL:
            updates["completed_at"] = now
        if errors is not None:
            updates["errors"] = errors
        return await self.repository.update(session.model_copy(update=updates, deep=True))

    async def record_result(
        self,
        session_id: UUID,
        result: ScrapingResult,
        *,
        result_reference: str | None = None,
    ) -> CollectionSession:
        """Associate a validated scraping result and choose its terminal business status."""
        session = await self.get(session_id)
        status = (
            CollectionStatus.COMPLETED
            if result.status.value == "completed"
            else CollectionStatus.PARTIAL_SUCCESS
            if result.status.value in {"partial", "no_documents"}
            else CollectionStatus.FAILED
            if result.status.value == "failed"
            else CollectionStatus.CANCELLED
        )
        now = datetime.now(UTC)
        updated = session.model_copy(
            update={
                "status": status,
                "updated_at": now,
                "completed_at": now,
                "scraping_result_reference": result_reference,
                "document_references": tuple(
                    reference
                    for document in result.documents
                    for reference in (document.raw_document, document.processed_document)
                    if reference is not None
                ),
                "statistics": result.statistics,
                "errors": result.errors,
                "version": session.version + 1,
            },
            deep=True,
        )
        return await self.repository.update(updated)

    async def record_error(
        self,
        session_id: UUID,
        error: ScrapingError,
        *,
        status: CollectionStatus = CollectionStatus.FAILED,
    ) -> CollectionSession:
        """Persist a terminal or interrupted error without hiding prior metadata."""
        session = await self.get(session_id)
        if status not in _TERMINAL:
            raise InvalidCollectionTransitionError("error status must be terminal")
        now = datetime.now(UTC)
        return await self.repository.update(
            session.model_copy(
                update={
                    "status": status,
                    "updated_at": now,
                    "completed_at": now,
                    "errors": (*session.errors, error),
                    "version": session.version + 1,
                },
                deep=True,
            )
        )
