"""Deterministic tests for collection session persistence and lifecycle rules."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest

from agentic_scraper.__main__ import main
from agentic_scraper.infrastructure.sqlite_sessions import SQLiteSessionRepository
from agentic_scraper.interfaces.session_repository import SessionConflictError, SessionNotFoundError
from agentic_scraper.models.collection_sessions import (
    CollectionSession,
    CollectionSessionFilter,
    CollectionStatus,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.scraping import (
    ScrapingError,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
    ScrapingStopReason,
)
from agentic_scraper.services.collection_sessions import (
    CollectionSessionService,
    InvalidCollectionTransitionError,
)

_NEXT_VERSION = 2


def request() -> DatasetRequest:
    """Build a small deterministic user request."""
    return DatasetRequest(prompt="Find universities in Rwanda")


def test_sqlite_session_survives_repository_reopen(tmp_path: Path) -> None:
    """A new repository instance can recover a previously committed session."""
    database = tmp_path / "sessions.sqlite3"
    first = CollectionSessionService(SQLiteSessionRepository(database))
    session = asyncio.run(first.create(request()))
    asyncio.run(first.transition(session.session_id, CollectionStatus.PLANNING))

    reopened = CollectionSessionService(SQLiteSessionRepository(database))
    recovered = asyncio.run(reopened.get(session.session_id))
    assert recovered.status is CollectionStatus.PLANNING
    assert recovered.version == _NEXT_VERSION
    assert (
        asyncio.run(reopened.list(CollectionSessionFilter(limit=10)))[0].session_id
        == session.session_id
    )
    assert len(asyncio.run(reopened.history(session.session_id))) == _NEXT_VERSION


def test_invalid_transition_and_stale_update_are_rejected(tmp_path: Path) -> None:
    """Lifecycle rules and optimistic concurrency protect session metadata."""
    database = tmp_path / "sessions.sqlite3"
    repository = SQLiteSessionRepository(database)
    service = CollectionSessionService(repository)
    session = asyncio.run(service.create(request()))
    with pytest.raises(InvalidCollectionTransitionError):
        asyncio.run(service.transition(session.session_id, CollectionStatus.COMPLETED))

    asyncio.run(service.transition(session.session_id, CollectionStatus.PLANNING))
    stale = session.model_copy(update={"version": 2})
    with pytest.raises(SessionConflictError):
        asyncio.run(repository.update(stale))


def test_service_handles_idempotence_and_unknown_sessions(tmp_path: Path) -> None:
    """Repeated transitions are idempotent while unknown identifiers fail clearly."""
    service = CollectionSessionService(SQLiteSessionRepository(tmp_path / "sessions.sqlite3"))
    session = asyncio.run(service.create(request()))
    planning = asyncio.run(service.transition(session.session_id, CollectionStatus.PLANNING))
    assert (
        asyncio.run(service.transition(session.session_id, CollectionStatus.PLANNING)) == planning
    )
    with pytest.raises(SessionNotFoundError):
        asyncio.run(service.get(uuid4()))


def test_session_contract_rejects_inverted_dates() -> None:
    """Timestamp ordering is validated before persistence."""
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="updated_at"):
        CollectionSession(
            request=request(),
            created_at=now,
            updated_at=now.replace(year=now.year - 1),
        )


@pytest.mark.parametrize("field", ["started_at", "completed_at"])
def test_session_contract_rejects_invalid_execution_dates(field: str) -> None:
    """Execution timestamps cannot precede their logical predecessors."""
    now = datetime.now(UTC)
    values = {
        "request": request(),
        "created_at": now,
        "updated_at": now,
        field: now - timedelta(seconds=1),
    }
    if field == "completed_at":
        values["started_at"] = now
    with pytest.raises(ValueError, match="must"):
        CollectionSession(**values)


def test_session_contract_rejects_completion_after_update() -> None:
    """A completion timestamp must be included in the latest update."""
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="completed_at"):
        CollectionSession(
            request=request(),
            created_at=now,
            updated_at=now,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        )


def test_service_records_terminal_result_and_references(tmp_path: Path) -> None:
    """A scraping result finalizes the session without copying document bytes."""
    service = CollectionSessionService(SQLiteSessionRepository(tmp_path / "sessions.sqlite3"))
    session = asyncio.run(service.create(request()))
    now = datetime.now(UTC)
    result = ScrapingResult(
        request_id=session.request.request_id,
        scraping_id=uuid4(),
        status=ScrapingStatus.NO_DOCUMENTS,
        statistics=ScrapingStatistics(
            sources_received=0,
            sources_processed=0,
            requests_attempted=0,
            successful_fetches=0,
            failed_fetches=0,
            skipped_sources=0,
            documents_created=0,
            total_download_bytes=0,
            duration_ms=1,
        ),
        stop_reason=ScrapingStopReason.NO_USABLE_DOCUMENTS,
        started_at=now,
        completed_at=now + timedelta(microseconds=1),
    )
    completed = asyncio.run(
        service.record_result(session.session_id, result, result_reference="result.json")
    )
    assert completed.status is CollectionStatus.PARTIAL_SUCCESS
    assert completed.scraping_result_reference == "result.json"
    assert completed.completed_at is not None


def test_service_rejects_terminal_error_status_as_non_terminal(tmp_path: Path) -> None:
    """Error recording cannot silently create an active session state."""
    service = CollectionSessionService(SQLiteSessionRepository(tmp_path / "sessions.sqlite3"))
    session = asyncio.run(service.create(request()))
    with pytest.raises(InvalidCollectionTransitionError, match="terminal"):
        asyncio.run(
            service.record_error(
                session.session_id,
                cast("ScrapingError", object()),
                status=CollectionStatus.PLANNING,
            )
        )


def test_cli_session_list_does_not_require_external_services(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Session inspection emits JSON using only the local repository."""
    monkeypatch.setenv("AGENTIC_SCRAPER_SESSION_DATABASE_PATH", str(tmp_path / "sessions.sqlite3"))
    assert main(["sessions", "list"]) == 0
    assert json.loads(capsys.readouterr().out) == []
