"""Tests for the production scraping composition boundary."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from agentic_scraper.core.config import ScrapingEngineSettings, Settings
from agentic_scraper.infrastructure.scraping_composition import (
    LocalArtifactSource,
    ProductionScrapingRunner,
    ScrapingCompositionError,
    create_scraping_runner,
)
from agentic_scraper.interfaces.document_store import StoragePolicyError
from agentic_scraper.models.discovery import DiscoveredSource
from agentic_scraper.models.planning import (
    CollectionConstraints,
    OperationalLimits,
    UserCollectionConstraints,
)
from agentic_scraper.models.scraping import DocumentReference, ScrapingBudget, ScrapingRequest


class FakeDNS:
    """Resolve the test host to one documentation address."""

    async def resolve(self, host: str) -> tuple[str, ...]:
        """Return a deterministic public address."""
        del host
        return ("93.184.216.34",)


def test_runner_composes_http_only_by_default(tmp_path: Path) -> None:
    """The default configuration does not require browser infrastructure."""
    settings = Settings(storage={"root": tmp_path})

    runner = ProductionScrapingRunner(settings)

    assert hasattr(runner, "run")
    assert runner.settings.browser.enabled is False


def test_browser_fallback_requires_browser_capability() -> None:
    """Fallback cannot silently activate an unavailable browser adapter."""
    settings = Settings(
        scraping=ScrapingEngineSettings(allow_browser_fallback=True),
    )

    with pytest.raises(ScrapingCompositionError, match="browser fallback"):
        ProductionScrapingRunner(settings)


def test_enabled_browser_requires_provisioned_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enabled browser mode fails explicitly when its sandbox is absent."""
    monkeypatch.setattr(
        "agentic_scraper.infrastructure.scraping_composition.OfflineSandbox.available",
        lambda _self: False,
    )
    settings = Settings(browser={"enabled": True})

    with pytest.raises(ScrapingCompositionError, match="sandbox is unavailable"):
        ProductionScrapingRunner(settings)


def test_local_artifact_source_rejects_traversal(tmp_path: Path) -> None:
    """Staging reads accept only files directly inside the private directory."""
    source = LocalArtifactSource(tmp_path)
    reference = DocumentReference(storage_key="nested/secret", size_bytes=1)

    with pytest.raises(StoragePolicyError), source.stream(reference):
        pass


def test_runner_factory_has_async_lifecycle() -> None:
    """The public factory yields a runner through an async context manager."""

    async def exercise() -> None:
        async with create_scraping_runner(Settings()) as runner:
            assert hasattr(runner, "run")

    asyncio.run(exercise())


def test_runner_executes_with_controlled_http_transport(tmp_path: Path) -> None:
    """A composed runner persists a deterministic document without Internet access."""
    request_id = uuid4()
    query_id = uuid4()
    result_id = uuid4()
    now = datetime.now(UTC)
    source = DiscoveredSource(
        url="https://example.org:443/data.html",
        discovery_queries=(query_id,),
        search_result_ids=(result_id,),
        discovered_at=now - timedelta(seconds=1),
    )
    request = ScrapingRequest(
        request_id=request_id,
        sources=(source,),
        constraints=CollectionConstraints(
            user=UserCollectionConstraints(),
            operational=OperationalLimits(max_sources=1, max_pages=2),
        ),
        budget=ScrapingBudget(
            max_pages=2,
            max_requests=2,
            max_duration_seconds=10,
            max_total_download_bytes=100_000,
            max_response_bytes=10_000,
            max_concurrent_requests=1,
        ),
        created_at=now,
    )

    def respond(incoming: httpx.Request) -> httpx.Response:
        if incoming.url.path == "/robots.txt":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                content=b"User-agent: *\nAllow: /\n",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            content=b"<html><body><h1>Alice</h1></body></html>",
        )

    settings = Settings(storage={"root": tmp_path})
    runner = ProductionScrapingRunner(
        settings,
        dns=FakeDNS(),
        transport=lambda _url, _address: httpx.MockTransport(respond),
    )

    result = asyncio.run(runner.run(request))

    assert result.documents
    assert result.fetch_results[0].content_reference is not None
    fetch_id = result.fetch_results[0].fetch_id.hex
    assert (tmp_path / "runs" / request_id.hex / fetch_id / "raw").is_file()
