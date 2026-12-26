"""Local evidence lifecycle with offline fetchers."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
import pytest
from pydantic import HttpUrl

from agentic_scraper.infrastructure.content_reader import LocalContentReader
from agentic_scraper.infrastructure.document_store import LocalDocumentStore
from agentic_scraper.interfaces.document_store import (
    DocumentConflictError,
    DocumentStore,
    InvalidReferenceError,
    StoragePolicyError,
)
from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ProcessedContent,
    ProcessingStatus,
)
from agentic_scraper.models.storage import StoragePolicy
from agentic_scraper.services.content_processing import ContentProcessor
from tests.integration.test_browser import Fixture, adapter
from tests.integration.test_httpx_fetcher import build, job
from tests.unit.test_content import job as sample

if TYPE_CHECKING:
    from pathlib import Path

    from agentic_scraper.models.planning import PlanReady

RUN = UUID(int=1)


@pytest.mark.parametrize("browser", [True, False])
def test_fetchers(plan_ready: PlanReady, tmp_path: Path, *, browser: bool) -> None:
    """Keep both original and rendered evidence after restart."""
    original = b"<html><body>Initial</body></html>"
    dom = b"<html><body>Rendered</body></html>"
    http = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(200, content=original, headers={"Content-Type": "text/html"}),
    )
    client = adapter(plan_ready, tmp_path, Fixture(dom), original) if browser else http
    task = job(plan_ready)
    result = asyncio.run(client.fetch(task))
    assert result.content_reference
    store: DocumentStore = LocalDocumentStore(RUN, StoragePolicy(root=tmp_path / "private"))
    receipt = asyncio.run(
        store.save(
            ContentProcessingRequest(request_id=task.request_id, fetch=result),
            LocalContentReader(tmp_path),
        )
    )
    assert asyncio.run(store.get(receipt.raw)) == original
    if browser:
        assert receipt.rendered
        assert asyncio.run(store.get(receipt.rendered)) == dom
    else:
        assert receipt.rendered is None
    (tmp_path / result.content_reference.storage_key).unlink()
    service = ContentProcessor(store)
    outcome = asyncio.run(asyncio.to_thread(service.process, receipt.request))
    assert outcome.processed_content
    saved = asyncio.run(store.save_processed(outcome))
    assert saved.prepared
    assert asyncio.run(store.load_processed(saved.prepared)) == outcome.processed_content
    assert saved.processing_status == outcome.status
    assert saved.raw == receipt.raw
    assert saved.rendered == receipt.rendered
    assert asyncio.run(store.exists(saved.prepared))
    reopened = LocalDocumentStore(RUN, StoragePolicy(root=tmp_path / "private"))
    assert asyncio.run(reopened.metadata(result.fetch_id)) == saved
    assert (
        ProcessedContent.model_validate_json(asyncio.run(reopened.get(saved.prepared)))
        == outcome.processed_content
    )
    assert outcome.processed_content.document.raw_document == receipt.raw
    assert outcome.processed_content.document.processed_document == receipt.rendered
    with pytest.raises(DocumentConflictError):
        asyncio.run(store.save_processed(outcome))


def test_recovery(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Allow retry after a durably recorded processing failure."""
    caplog.set_level(logging.INFO)
    body = b"private"
    (tmp_path / "fixture").write_bytes(body)
    store = LocalDocumentStore(RUN, StoragePolicy(root=tmp_path / "objects"))
    request = sample(body)
    url = HttpUrl("https://example.org/page?bearer=hidden#private")
    request = request.model_copy(
        update={"fetch": request.fetch.model_copy(update={"original_url": url, "final_url": url})}
    )
    receipt = asyncio.run(store.save(request, LocalContentReader(tmp_path)))
    assert receipt.request.fetch.original_url.query is None
    assert receipt.request.fetch.final_url
    assert receipt.request.fetch.final_url.fragment is None
    processor = ContentProcessor(store)
    failed = processor.process(receipt.request, b"changed")
    saved = asyncio.run(store.save_processed(failed))
    assert saved.processing_status == ProcessingStatus.FAILED
    assert saved.errors
    assert not saved.prepared
    assert asyncio.run(store.metadata(request.fetch.fetch_id)) == saved
    assert asyncio.run(store.get(saved.raw)) == body
    success = processor.process(receipt.request)
    assert success.processed_content
    with pytest.raises(StoragePolicyError):
        asyncio.run(store.save_processed(success.model_copy(update={"request_id": UUID(int=987)})))
    wrong = success.processed_content.model_copy(update={"sha256": "f" * 64})
    with pytest.raises(InvalidReferenceError):
        asyncio.run(store.save_processed(success.model_copy(update={"processed_content": wrong})))
    correct = asyncio.run(store.save_processed(success))
    assert correct.prepared
    assert asyncio.run(store.metadata(request.fetch.fetch_id)) == correct
    assert "hidden" not in caplog.text
    assert "private" not in caplog.text
    assert str(request.fetch.fetch_id) in caplog.text
