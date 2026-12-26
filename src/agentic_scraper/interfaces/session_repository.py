"""Persistence port for collection session metadata."""

from builtins import list as builtins_list
from typing import Protocol
from uuid import UUID

from agentic_scraper.models.collection_sessions import CollectionSession, CollectionSessionFilter


class SessionRepositoryError(RuntimeError):
    """Base error for session persistence failures."""


class SessionNotFoundError(SessionRepositoryError):
    """Raised when an operation targets an unknown session."""


class SessionConflictError(SessionRepositoryError):
    """Raised when an optimistic update observes a stale session version."""


class SessionRepository(Protocol):
    """Async persistence boundary for collection session metadata."""

    async def create(self, session: CollectionSession) -> CollectionSession:
        """Persist a new session."""

    async def get(self, session_id: UUID) -> CollectionSession | None:
        """Return a session or None when it is unknown."""

    async def update(self, session: CollectionSession) -> CollectionSession:
        """Persist one optimistic version of a session."""

    async def list(self, filters: CollectionSessionFilter) -> list[CollectionSession]:
        """Return bounded, newest-first session history."""

    async def history(self, session_id: UUID) -> builtins_list[CollectionSession]:
        """Return all committed versions of one session, oldest first."""
