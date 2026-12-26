"""Production composition root for mission-scoped scraping resources."""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import httpx

from agentic_scraper.infrastructure.browser_sandbox import OfflineSandbox
from agentic_scraper.infrastructure.crawl4ai_fetcher import Crawl4AIFetcher
from agentic_scraper.infrastructure.document_store import LocalDocumentStore
from agentic_scraper.infrastructure.http_dispatch import Dispatch, SecureRobots
from agentic_scraper.infrastructure.httpx_fetcher import HTTPXFetcher
from agentic_scraper.infrastructure.pinned import PinnedTransport, SystemResolver
from agentic_scraper.interfaces.document_store import ArtifactSource, StoragePolicyError
from agentic_scraper.services.access import AccessPolicyService, DNSResolver
from agentic_scraper.services.access_limits import RateLimiter, ResourceGuard
from agentic_scraper.services.content_processing import ContentProcessor
from agentic_scraper.services.scraping_engine import (
    HttpFirstSelection,
    ScrapingEngine,
)

if TYPE_CHECKING:
    from agentic_scraper.core.config import Settings
    from agentic_scraper.models.scraping import DocumentReference, ScrapingRequest, ScrapingResult
    from agentic_scraper.workflows.collection import ScrapingRunner


class ScrapingCompositionError(RuntimeError):
    """Raised when production scraping dependencies cannot be assembled safely."""


TransportFactory = Callable[[httpx.URL, str], httpx.AsyncBaseTransport]


class ProductionScrapingRunner:
    """Create one isolated, policy-bound engine for each scraping mission."""

    def __init__(
        self,
        settings: Settings,
        *,
        dns: DNSResolver | None = None,
        transport: TransportFactory = PinnedTransport,
    ) -> None:
        """Store immutable configuration and injectable network boundaries."""
        self.settings = settings
        self.dns = dns or SystemResolver()
        self.transport = transport
        self._validate_configuration()

    async def run(self, request: ScrapingRequest) -> ScrapingResult:
        """Run a mission with fresh bounded admission state and private staging."""
        guard = ResourceGuard(request.budget)
        limiter = RateLimiter(self.settings.access)
        service = AccessPolicyService(
            request.constraints,
            guard,
            limiter,
            self.dns,
            SecureRobots(),
        )
        dispatch = Dispatch(service, self.transport)
        async with _staging() as staging_path:
            http = HTTPXFetcher(dispatch, staging_path)
            browser = None
            if self.settings.browser.enabled:
                browser = Crawl4AIFetcher(http, self.settings.browser)
            store = LocalDocumentStore(request.request_id, self.settings.storage)
            processor = ContentProcessor(limits=self.settings.processing)
            engine = ScrapingEngine(
                selector=HttpFirstSelection(
                    http=http,
                    browser=browser,
                    allow_fallback=self.settings.scraping.allow_browser_fallback,
                ),
                store=store,
                staging=LocalArtifactSource(staging_path),
                processor=processor,
                concurrency=self.settings.scraping.max_concurrency,
                domain_concurrency=self.settings.scraping.max_domain_concurrency,
            )
            return await engine.run(request)

    def _validate_configuration(self) -> None:
        """Reject unsafe or unavailable optional capabilities before a mission starts."""
        storage_root = self.settings.storage.root
        if storage_root.exists() and not storage_root.is_dir():
            msg = "document storage root is not a directory"
            raise ScrapingCompositionError(msg)
        parent = storage_root
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.exists() or not os.access(parent, os.W_OK):
            msg = "document storage root is not writable"
            raise ScrapingCompositionError(msg)
        if self.settings.browser.enabled and not OfflineSandbox().available():
            msg = "browser scraping is enabled but the offline browser sandbox is unavailable"
            raise ScrapingCompositionError(msg)
        if self.settings.scraping.allow_browser_fallback and not self.settings.browser.enabled:
            msg = "browser fallback requires browser.enabled=true"
            raise ScrapingCompositionError(msg)


@asynccontextmanager
async def create_scraping_runner(settings: Settings) -> AsyncIterator[ScrapingRunner]:
    """Yield a production runner and provide an explicit lifecycle boundary."""
    yield ProductionScrapingRunner(settings)


@asynccontextmanager
async def _staging() -> AsyncIterator[Path]:
    """Provide a private mission staging directory and always remove it afterwards."""
    with tempfile.TemporaryDirectory(prefix="agentic-scraper-") as directory:
        yield Path(directory)


class LocalArtifactSource(ArtifactSource):
    """Expose only regular files from the private mission staging directory."""

    def __init__(self, directory: Path) -> None:
        """Bind one private staging directory."""
        self.directory = directory

    @contextmanager
    def stream(self, reference: DocumentReference) -> Iterator[BinaryIO]:
        """Open a validated staging artifact without following path traversal."""
        if reference.storage_key != Path(reference.storage_key).name or reference.storage_key in {
            "",
            ".",
            "..",
        }:
            raise StoragePolicyError
        path = self.directory / reference.storage_key
        if path.parent != self.directory or not path.is_file():
            raise StoragePolicyError
        with path.open("rb") as stream:
            yield stream


__all__ = (
    "ProductionScrapingRunner",
    "ScrapingCompositionError",
    "create_scraping_runner",
)
