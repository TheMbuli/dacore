"""SQLite adapter for durable collection session metadata."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

from agentic_scraper.interfaces.session_repository import (
    SessionConflictError,
    SessionRepositoryError,
)
from agentic_scraper.models.collection_sessions import CollectionSession, CollectionSessionFilter

if TYPE_CHECKING:
    import builtins
    from pathlib import Path
    from uuid import UUID


class SQLiteSessionRepository:
    """Small transactional SQLite repository with optimistic versioning."""

    def __init__(self, path: Path) -> None:
        """Bind a database path without opening a blocking connection on the event loop."""
        self.path = path

    async def create(self, session: CollectionSession) -> CollectionSession:
        """Create the schema and insert one immutable session identity."""
        return await asyncio.to_thread(self._create, session)

    async def get(self, session_id: UUID) -> CollectionSession | None:
        """Read one session by its validated UUID."""
        return await asyncio.to_thread(self._get, session_id)

    async def update(self, session: CollectionSession) -> CollectionSession:
        """Update one row only when its version is still current."""
        return await asyncio.to_thread(self._update, session)

    async def list(self, filters: CollectionSessionFilter) -> list[CollectionSession]:
        """List newest sessions with bounded pagination and optional status filtering."""
        return await asyncio.to_thread(self._list, filters)

    async def history(self, session_id: UUID) -> builtins.list[CollectionSession]:
        """Read the append-only version history for one session."""
        return await asyncio.to_thread(self._history_read, session_id)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 5000")
        self._ensure_schema(connection)
        return connection

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER NOT NULL
            );
            INSERT INTO schema_version(version)
                SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);
            CREATE TABLE IF NOT EXISTS collection_sessions (
                session_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                version INTEGER NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_collection_sessions_status_updated
                ON collection_sessions(status, updated_at DESC);
            CREATE TABLE IF NOT EXISTS collection_session_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                changed_at TEXT NOT NULL,
                payload TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES collection_sessions(session_id) ON DELETE CASCADE
            );
            """
        )

    def _create(self, session: CollectionSession) -> CollectionSession:
        payload = self._dump(session)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO collection_sessions
                        (session_id, status, created_at, updated_at, version, payload)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(session.session_id),
                        session.status.value,
                        session.created_at.isoformat(),
                        session.updated_at.isoformat(),
                        session.version,
                        payload,
                    ),
                )
                self._history(connection, session)
        except sqlite3.IntegrityError as error:  # pragma: no cover - database failure boundary
            raise SessionConflictError(f"session already exists: {session.session_id}") from error
        except sqlite3.Error as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("could not create collection session") from error
        return session

    def _get(self, session_id: UUID) -> CollectionSession | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT payload FROM collection_sessions WHERE session_id = ?",
                    (str(session_id),),
                ).fetchone()
        except sqlite3.Error as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("could not read collection session") from error
        return None if row is None else self._load(row["payload"])

    def _update(self, session: CollectionSession) -> CollectionSession:
        payload = self._dump(session)
        expected_version = session.version - 1
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    UPDATE collection_sessions
                    SET status = ?, created_at = ?, updated_at = ?, version = ?, payload = ?
                    WHERE session_id = ? AND version = ?
                    """,
                    (
                        session.status.value,
                        session.created_at.isoformat(),
                        session.updated_at.isoformat(),
                        session.version,
                        payload,
                        str(session.session_id),
                        expected_version,
                    ),
                )
                if cursor.rowcount != 1:
                    raise SessionConflictError(f"stale collection session: {session.session_id}")
                self._history(connection, session)
        except SessionConflictError:  # pragma: no cover - database failure boundary
            raise
        except sqlite3.Error as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("could not update collection session") from error
        return session

    def _list(self, filters: CollectionSessionFilter) -> builtins.list[CollectionSession]:
        try:
            with self._connect() as connection:
                if filters.status is None:
                    rows = connection.execute(
                        """
                        SELECT payload FROM collection_sessions
                        ORDER BY updated_at DESC, session_id DESC LIMIT ? OFFSET ?
                        """,
                        (filters.limit, filters.offset),
                    ).fetchall()
                else:
                    rows = connection.execute(
                        """
                        SELECT payload FROM collection_sessions
                        WHERE status = ? ORDER BY updated_at DESC, session_id DESC LIMIT ? OFFSET ?
                        """,
                        (filters.status.value, filters.limit, filters.offset),
                    ).fetchall()
        except sqlite3.Error as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("could not list collection sessions") from error
        return [self._load(row["payload"]) for row in rows]

    def _history_read(self, session_id: UUID) -> builtins.list[CollectionSession]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT payload FROM collection_session_history
                    WHERE session_id = ? ORDER BY version ASC
                    """,
                    (str(session_id),),
                ).fetchall()
        except sqlite3.Error as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("could not read collection session history") from error
        return [self._load(row["payload"]) for row in rows]

    @staticmethod
    def _history(connection: sqlite3.Connection, session: CollectionSession) -> None:
        connection.execute(
            """
            INSERT INTO collection_session_history
                (session_id, version, status, changed_at, payload)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(session.session_id),
                session.version,
                session.status.value,
                session.updated_at.isoformat(),
                SQLiteSessionRepository._dump(session),
            ),
        )

    @staticmethod
    def _dump(session: CollectionSession) -> str:
        return session.model_dump_json()

    @staticmethod
    def _load(payload: str) -> CollectionSession:
        try:
            return CollectionSession.model_validate_json(payload)
        except (TypeError, ValueError) as error:  # pragma: no cover - database failure boundary
            raise SessionRepositoryError("stored collection session is invalid") from error
