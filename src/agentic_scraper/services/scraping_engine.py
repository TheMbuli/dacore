"""Deterministic orchestration for one bounded scraping mission.

The engine deliberately depends on protocols and provider-neutral contracts.  It does
not know about LangGraph, LLMs, or a particular persistence implementation.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import urldefrag
from uuid import UUID, uuid5

from agentic_scraper.interfaces.document_store import (
    ArtifactSource,
    DocumentStore,
    DocumentStoreError,
)
from agentic_scraper.interfaces.fetcher import Fetcher, FetcherError
from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ContentProcessingResult,
    ProcessingStatus,
)
from agentic_scraper.models.discovery import DiscoveredSource, SourcePriority
from agentic_scraper.models.scraping import (
    FetchMethod,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapedDocument,
    ScrapingError,
    ScrapingErrorCode,
    ScrapingRequest,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
    ScrapingStopReason,
)

LOG = logging.getLogger(__name__)
_TASK_NAMESPACE = UUID("f45b8c1c-7f45-4d0f-a9cf-22e1377fd0d4")


class ContentProcessor(Protocol):
    """Synchronous boundary for bounded, offline content processing."""

    def process(
        self, request: ContentProcessingRequest, content: bytes | None = None
    ) -> ContentProcessingResult:
        """Process one already-authorized artifact."""
        ...


class FetcherSelectionStrategy(Protocol):
    """Select a fetcher without making an external or model-driven decision."""

    @property
    def browser(self) -> Fetcher | None:
        """Return the optional browser adapter used for explicit fallback."""
        ...

    def select(self, source: DiscoveredSource) -> Fetcher:
        """Return the deterministic adapter for a source."""
        ...

    def fallback_allowed(self, source: DiscoveredSource, fetch: FetchResult) -> bool:
        """Return whether a rendered fallback is explicitly permitted."""
        ...


@dataclass(frozen=True, slots=True)
class HttpFirstSelection:
    """HTTP-first policy with an explicit allow-list for browser retrieval."""

    http: Fetcher
    browser: Fetcher | None = None
    browser_source_ids: frozenset[UUID] = frozenset()
    allow_fallback: bool = False

    def select(self, source: DiscoveredSource) -> Fetcher:
        """Prefer the browser only for its explicit trusted allow-list."""
        if self.browser is not None and source.source_id in self.browser_source_ids:
            return self.browser
        return self.http

    def fallback_allowed(self, source: DiscoveredSource, fetch: FetchResult) -> bool:
        """Permit fallback only for a successful HTML response."""
        return (
            self.allow_fallback
            and self.browser is not None
            and source.source_id not in self.browser_source_ids
            and fetch.status is FetchStatus.SUCCEEDED
            and fetch.fetch_method is FetchMethod.HTTP
            and fetch.content_type == "text/html"
        )


class EngineError(RuntimeError):
    """Unexpected composition error that prevents a trustworthy mission result."""


@dataclass(frozen=True, slots=True)
class _TaskOutcome:
    order: int
    source: DiscoveredSource
    fetches: tuple[FetchResult, ...] = ()
    documents: tuple[ScrapedDocument, ...] = ()
    errors: tuple[ScrapingError, ...] = ()
    warnings: tuple[str, ...] = ()


def _now() -> datetime:
    return datetime.now(UTC)


def _error(
    *,
    code: ScrapingErrorCode,
    source_id: UUID,
    fetch_id: UUID,
    retryable: bool = False,
    occurred_at: datetime | None = None,
) -> ScrapingError:
    return ScrapingError(
        error_code=code,
        message=code.value,
        source_id=source_id,
        fetch_id=fetch_id,
        retryable=retryable,
        occurred_at=occurred_at or _now(),
    )


def _synthetic(
    request: FetchRequest,
    status: FetchStatus,
    code: ScrapingErrorCode,
) -> FetchResult:
    now = _now()
    return FetchResult(
        fetch_id=request.fetch_id,
        source_id=request.source_id,
        original_url=request.url,
        status=status,
        duration_ms=0,
        retrieved_at=now,
        error=_error(
            code=code,
            source_id=request.source_id,
            fetch_id=request.fetch_id,
            occurred_at=now,
        ),
    )


def _canonical(source: DiscoveredSource) -> str:
    return urldefrag(str(source.canonical_url or source.url)).url


class ScrapingEngine:
    """Run a source collection with bounded workers and stable aggregation."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        selector: FetcherSelectionStrategy,
        store: DocumentStore,
        staging: ArtifactSource,
        processor: ContentProcessor,
        concurrency: int | None = None,
        domain_concurrency: int = 1,
        render_probe: Callable[[bytes], bool] | None = None,
    ) -> None:
        """Bind all external boundaries and immutable concurrency limits."""
        if concurrency is not None and concurrency < 1:
            msg = "concurrency must be positive"
            raise ValueError(msg)
        if domain_concurrency < 1:
            msg = "domain_concurrency must be positive"
            raise ValueError(msg)
        self.selector = selector
        self.store = store
        self.staging = staging
        self.processor = processor
        self.concurrency = concurrency
        self.domain_concurrency = domain_concurrency
        self.render_probe = render_probe or self._default_render_probe

    @staticmethod
    def _default_render_probe(data: bytes) -> bool:
        """Use only a conservative, deterministic signal for browser fallback."""
        lowered = data[:256_000].lower()
        return (
            b"<script" in lowered
            and (b'id="app"' in lowered or b"id='app'" in lowered)
            and b"captcha" not in lowered
            and b"cloudflare" not in lowered
        )

    def _ordered_sources(self, request: ScrapingRequest) -> tuple[DiscoveredSource, ...]:
        seen: set[str] = set()
        unique: list[tuple[int, DiscoveredSource]] = []
        rank = {SourcePriority.HIGH: 0, SourcePriority.NORMAL: 1, SourcePriority.LOW: 2}
        for index, source in enumerate(request.sources):
            key = _canonical(source)
            if key in seen:
                continue
            seen.add(key)
            unique.append((index, source))
        unique.sort(key=lambda item: (rank[item[1].priority], item[0]))
        return tuple(source for _, source in unique)

    def _fetch_request(self, request: ScrapingRequest, source: DiscoveredSource) -> FetchRequest:
        timeout = min(request.budget.max_duration_seconds, 3_600.0)
        limit = min(request.budget.max_response_bytes, request.budget.max_total_download_bytes)
        return FetchRequest(
            request_id=request.request_id,
            source_id=source.source_id,
            url=source.url,
            expected_document_type=source.source_type,
            timeout_seconds=timeout,
            max_response_bytes=limit,
        )

    async def _process(
        self, request: ScrapingRequest, fetch: FetchResult
    ) -> tuple[tuple[ScrapedDocument, ...], FetchResult]:
        receipt = await self.store.save(
            ContentProcessingRequest(request_id=request.request_id, fetch=fetch),
            self.staging,
        )
        persisted = receipt.request
        reference = receipt.rendered or receipt.raw
        content = await self.store.get(reference)
        result = await asyncio.to_thread(
            self.processor.process,
            persisted,
            content,
        )
        if result.status not in {ProcessingStatus.SUCCESS, ProcessingStatus.PARTIAL}:
            await self.store.save_processed(result)
            return (), persisted.fetch
        await self.store.save_processed(result)
        if result.processed_content is None:
            return (), persisted.fetch
        return (result.processed_content.document,), persisted.fetch

    async def _probe_staging(self, fetch: FetchResult) -> bytes | None:
        """Read a bounded staging artifact without confusing it with permanent storage."""
        reference = fetch.content_reference
        if reference is None:
            return None

        def read() -> bytes:
            with self.staging.stream(reference) as stream:
                return stream.read(reference.size_bytes + 1)

        return await asyncio.to_thread(read)

    async def _run_source(  # noqa: C901, PLR0912
        self,
        request: ScrapingRequest,
        source: DiscoveredSource,
        order: int,
        cancel_event: asyncio.Event | None,
    ) -> _TaskOutcome:
        fetch_request = self._fetch_request(request, source)
        if cancel_event is not None and cancel_event.is_set():
            return _TaskOutcome(
                order,
                source,
                fetches=(
                    _synthetic(
                        fetch_request,
                        FetchStatus.CANCELLED,
                        ScrapingErrorCode.CANCELLED,
                    ),
                ),
            )
        fetcher = self.selector.select(source)
        try:
            result = await fetcher.fetch(fetch_request)
        except asyncio.CancelledError:
            raise
        except FetcherError:
            result = _synthetic(fetch_request, FetchStatus.FAILED, ScrapingErrorCode.INTERNAL_ERROR)
        fetches: list[FetchResult] = [result]
        errors: list[ScrapingError] = [result.error] if result.error else []
        if result.status is not FetchStatus.SUCCEEDED:
            return _TaskOutcome(order, source, tuple(fetches), errors=tuple(errors))

        if self.selector.fallback_allowed(source, result) and self.selector.browser is not None:
            try:
                reference = result.content_reference
                if reference is not None:
                    body = await self._probe_staging(result)
                    if body is not None and self.render_probe(body):
                        browser_request = fetch_request.model_copy(
                            update={"fetch_id": uuid5(fetch_request.fetch_id, "browser")}
                        )
                        rendered = await self.selector.browser.fetch(browser_request)
                        fetches.append(rendered)
                        if rendered.status is FetchStatus.SUCCEEDED:
                            result = rendered
                        elif rendered.error:
                            errors.append(rendered.error)
            except DocumentStoreError:
                errors.append(
                    _error(
                        code=ScrapingErrorCode.INTERNAL_ERROR,
                        source_id=source.source_id,
                        fetch_id=result.fetch_id,
                    )
                )

        if result.status is not FetchStatus.SUCCEEDED:
            return _TaskOutcome(order, source, tuple(fetches), errors=tuple(errors))
        try:
            documents, persisted_fetch = await self._process(request, result)
            for index, fetch in enumerate(fetches):
                if fetch.fetch_id == persisted_fetch.fetch_id:
                    fetches[index] = persisted_fetch
                    break
        except DocumentStoreError:
            error = _error(
                code=ScrapingErrorCode.INTERNAL_ERROR,
                source_id=source.source_id,
                fetch_id=result.fetch_id,
            )
            return _TaskOutcome(order, source, tuple(fetches), errors=(*errors, error))
        return _TaskOutcome(
            order, source, tuple(fetches), documents=documents, errors=tuple(errors)
        )

    async def run(  # noqa: C901, PLR0912, PLR0915
        self, request: ScrapingRequest, cancel_event: asyncio.Event | None = None
    ) -> ScrapingResult:
        """Execute the mission; cancellation of the caller propagates cleanly."""
        started = _now()
        sources = self._ordered_sources(request)
        maximum = min(
            request.budget.max_concurrent_requests,
            self.concurrency or request.budget.max_concurrent_requests,
        )
        domain_slots: dict[str, asyncio.Semaphore] = {}
        outcomes: list[_TaskOutcome] = []
        cursor = 0
        queue: asyncio.Queue[tuple[int, DiscoveredSource] | None] = asyncio.Queue(
            maxsize=max(1, maximum * 2)
        )

        async def worker() -> None:
            while True:
                item = await queue.get()
                try:
                    if item is None:
                        return
                    order, source = item
                    host = (source.url.host or "").rstrip(".").lower()
                    slot = domain_slots.setdefault(host, asyncio.Semaphore(self.domain_concurrency))
                    async with slot:
                        outcomes.append(
                            await self._run_source(request, source, order, cancel_event)
                        )
                finally:
                    queue.task_done()

        workers = [asyncio.create_task(worker()) for _ in range(min(maximum, max(1, len(sources))))]
        try:
            for cursor, source in enumerate(sources):
                await queue.put((cursor, source))
            for _ in workers:
                await queue.put(None)
            timeout = request.budget.max_duration_seconds
            try:
                async with asyncio.timeout(timeout):
                    await queue.join()
            except TimeoutError:
                for task in workers:
                    task.cancel()
                outcomes.extend(
                    _TaskOutcome(
                        index,
                        source,
                        fetches=(
                            _synthetic(
                                self._fetch_request(request, source),
                                FetchStatus.CANCELLED,
                                ScrapingErrorCode.TIMEOUT,
                            ),
                        ),
                    )
                    for index, source in enumerate(sources)
                    if index not in {outcome.order for outcome in outcomes}
                )
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        outcomes.sort(key=lambda outcome: outcome.order)
        fetches = tuple(fetch for outcome in outcomes for fetch in outcome.fetches)
        documents = tuple(document for outcome in outcomes for document in outcome.documents)
        errors = tuple(error for outcome in outcomes for error in outcome.errors)
        warnings = tuple(warning for outcome in outcomes for warning in outcome.warnings)
        completed = _now()
        statuses = {fetch.status for fetch in fetches}
        if not sources:
            status, reason = ScrapingStatus.NO_DOCUMENTS, ScrapingStopReason.NO_FETCHABLE_SOURCES
        elif documents and statuses == {FetchStatus.SUCCEEDED} and not errors:
            status, reason = ScrapingStatus.COMPLETED, ScrapingStopReason.OBJECTIVE_REACHED
        elif documents:
            status = ScrapingStatus.PARTIAL
            reason = (
                ScrapingStopReason.BUDGET_EXHAUSTED
                if FetchStatus.CANCELLED in statuses
                else ScrapingStopReason.OBJECTIVE_REACHED
            )
        elif FetchStatus.CANCELLED in statuses:
            status, reason = ScrapingStatus.CANCELLED, ScrapingStopReason.CANCELLED
        elif errors or FetchStatus.FAILED in statuses:
            status, reason = ScrapingStatus.FAILED, ScrapingStopReason.CRITICAL_ERROR
        else:
            status, reason = ScrapingStatus.NO_DOCUMENTS, ScrapingStopReason.NO_USABLE_DOCUMENTS
        stats = ScrapingStatistics(
            sources_received=len(sources),
            sources_processed=len(
                {fetch.source_id for fetch in fetches if fetch.status is not FetchStatus.SKIPPED}
            ),
            requests_attempted=sum(
                fetch.status in {FetchStatus.SUCCEEDED, FetchStatus.FAILED} for fetch in fetches
            ),
            successful_fetches=sum(fetch.status is FetchStatus.SUCCEEDED for fetch in fetches),
            failed_fetches=sum(fetch.status is FetchStatus.FAILED for fetch in fetches),
            skipped_fetches=sum(fetch.status is FetchStatus.SKIPPED for fetch in fetches),
            cancelled_fetches=sum(fetch.status is FetchStatus.CANCELLED for fetch in fetches),
            skipped_sources=len(
                {
                    source.source_id
                    for source in sources
                    if fetches
                    and all(
                        fetch.status is FetchStatus.SKIPPED
                        for fetch in fetches
                        if fetch.source_id == source.source_id
                    )
                }
            ),
            documents_created=len(documents),
            total_download_bytes=sum(fetch.size_bytes or 0 for fetch in fetches),
            duration_ms=max(0, int((completed - started).total_seconds() * 1000)),
        )
        return ScrapingResult(
            request_id=request.request_id,
            scraping_id=request.scraping_id,
            status=status,
            fetch_results=fetches,
            documents=documents,
            statistics=stats,
            errors=errors,
            warnings=warnings,
            stop_reason=reason,
            started_at=started,
            completed_at=completed,
        )


__all__ = [
    "ContentProcessor",
    "EngineError",
    "FetcherSelectionStrategy",
    "HttpFirstSelection",
    "ScrapingEngine",
]
