"""Private file preparation through both real acquisition adapters."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import ValidationError

from agentic_scraper.infrastructure.content_reader import LocalContentReader
from agentic_scraper.models.content import ContentProcessingRequest, ProcessingStatus
from agentic_scraper.services.content_processing import ContentProcessor
from tests.integration.test_browser import Fixture, adapter
from tests.integration.test_httpx_fetcher import build, job
from tests.unit.test_content import job as fixture_job
from tests.unit.test_scraping_models import make_completed_result

if TYPE_CHECKING:
    from pathlib import Path

    from agentic_scraper.models.planning import PlanReady


def test_http(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Carry the HTTP charset and evidence through a bounded private read."""
    body = b"Caf\xe9\r\n\r\nBonjour"
    client = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(
            200, content=body, headers={"Content-Type": 'text/plain; charset="iso-8859-1"'}
        ),
    )
    request = job(plan_ready)
    fetch = asyncio.run(client.fetch(request))
    assert fetch.content_reference
    assert fetch.declared_charset == "iso-8859-1"
    guard = client.dispatch.service.guard
    op = ContentProcessingRequest(request_id=request.request_id, fetch=fetch)
    service = ContentProcessor(LocalContentReader(tmp_path), guard=guard)
    result = service.process(op)
    assert result.status == ProcessingStatus.SUCCESS
    assert result.processed_content
    assert result.processed_content.document.raw_document == fetch.content_reference
    assert result.processed_content.blocks[0].text == "Café"
    assert result.processed_content.blocks[-1].text == "Bonjour"
    assert result.request_id == request.request_id
    assert result.processed_content == service.process(op).processed_content
    assert guard.downloaded.total() == len(body)
    assert (tmp_path / fetch.content_reference.storage_key).read_bytes() == body


def test_browser(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Quote the rendered artifact while preserving original evidence."""
    initial = b"<html><body><script>content()</script></body></html>"
    rendered = b"<html><body><p>Ready</p></body></html>"
    request = job(plan_ready)
    fetch = asyncio.run(adapter(plan_ready, tmp_path, Fixture(rendered), initial).fetch(request))
    op = ContentProcessingRequest(request_id=request.request_id, fetch=fetch)
    result = ContentProcessor(LocalContentReader(tmp_path)).process(op)
    assert result.status == ProcessingStatus.PARTIAL
    content = result.processed_content
    assert content
    assert content.document.raw_document == fetch.initial_content_reference
    assert content.document.processed_document == fetch.content_reference
    assert content.document.original_url == request.url
    assert content.document.final_url == fetch.final_url
    assert content.blocks[-1].text == "Ready"
    assert content.blocks[-1].provenance.basis == "rendered"
    assert content.blocks[-1].provenance.locator == "/html[1]/body[1]/p[1]/text()[1]"
    assert len(list(tmp_path.iterdir())) == len([initial, rendered])
    aggregate = make_completed_result()
    report = aggregate.model_dump() | {
        "request_id": request.request_id,
        "fetch_results": (fetch,),
        "documents": (content.document,),
        "statistics": aggregate.statistics.model_copy(
            update={"total_download_bytes": len(rendered)}
        ),
    }
    assert type(aggregate).model_validate(report).documents == (content.document,)
    invalid = content.document.model_copy(update={"processed_document": None})
    with pytest.raises(ValidationError, match="rendered reference"):
        type(aggregate).model_validate(report | {"documents": (invalid,)})


def test_local_boundary(tmp_path: Path) -> None:
    """Reject substituted content, indirect keys and symlinks."""
    request = fixture_job(b"private")
    reader = LocalContentReader(tmp_path)
    service = ContentProcessor(reader)
    file = tmp_path / "fixture"
    assert service.process(request).errors == ("read_error",)
    file.symlink_to(tmp_path / "another")
    assert service.process(request).errors == ("read_error",)
    file.unlink()
    file.write_bytes(b"wrong")
    assert service.process(request).errors
    file.write_bytes(b"changed")
    assert service.process(request).errors == ("integrity_error",)
    ref = request.fetch.content_reference
    assert ref
    with pytest.raises(OSError, match=r"\A\Z"):
        reader.read(ref.model_copy(update={"storage_key": "sub/fixture"}), limit=100)
    assert file.read_bytes() == b"changed"
