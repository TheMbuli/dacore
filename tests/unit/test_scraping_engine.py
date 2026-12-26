"""Deterministic orchestration tests with in-memory adapters."""

# mypy: ignore-errors
# Test doubles intentionally implement only the protocol surface needed by these tests.
# ruff: noqa: ANN001,ANN201,ANN204,ARG002,D101,D102,D103,D107,PLC0415,PLR2004,PT018

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from agentic_scraper.interfaces.fetcher import FetcherError
from agentic_scraper.models.content import ContentProcessingRequest, ContentProcessingResult
from agentic_scraper.models.discovery import DiscoveredSource, DiscoverySourceType, SourcePriority
from agentic_scraper.models.planning import (
    CollectionConstraints,
    OperationalLimits,
    UserCollectionConstraints,
)
from agentic_scraper.models.scraping import (
    ChecksumAlgorithm,
    DocumentReference,
    FetchMethod,
    FetchResult,
    FetchStatus,
    ScrapingBudget,
    ScrapingRequest,
    ScrapingStatus,
)
from agentic_scraper.services.content_processing import ContentProcessor
from agentic_scraper.services.scraping_engine import HttpFirstSelection, ScrapingEngine

DATA = b"<html><body><h1>hello</h1></body></html>"


def source(
    source_id: UUID, url: str, priority: SourcePriority = SourcePriority.NORMAL
) -> DiscoveredSource:
    now = datetime.now(UTC)
    return DiscoveredSource(
        source_id=source_id,
        url=url,
        canonical_url=url,
        source_type=DiscoverySourceType.HTML_PAGE,
        priority=priority,
        discovery_queries=(uuid4(),),
        search_result_ids=(uuid4(),),
        discovered_at=now,
    )


def request(sources: tuple[DiscoveredSource, ...]) -> ScrapingRequest:
    return ScrapingRequest(
        request_id=uuid4(),
        sources=sources,
        budget=ScrapingBudget(
            max_pages=10,
            max_requests=10,
            max_duration_seconds=10,
            max_total_download_bytes=100_000,
            max_response_bytes=10_000,
            max_concurrent_requests=3,
        ),
        constraints=CollectionConstraints(
            user=UserCollectionConstraints(),
            operational=OperationalLimits(max_sources=10, max_pages=10),
        ),
        created_at=datetime.now(UTC),
    )


@dataclass
class FakeFetcher:
    fail: bool = False
    calls: list[UUID] | None = None

    async def fetch(self, fetch_request):
        if self.calls is not None:
            self.calls.append(fetch_request.source_id)
        if self.fail:
            raise FetcherError
        import hashlib

        reference = DocumentReference(
            storage_key=f"stage-{fetch_request.source_id}",
            size_bytes=len(DATA),
            content_type="text/html",
            checksum=hashlib.sha256(DATA).hexdigest(),
            checksum_algorithm=ChecksumAlgorithm.SHA256,
        )
        return FetchResult(
            fetch_id=fetch_request.fetch_id,
            source_id=fetch_request.source_id,
            original_url=fetch_request.url,
            final_url=fetch_request.url,
            status=FetchStatus.SUCCEEDED,
            http_status=200,
            content_type="text/html",
            size_bytes=len(DATA),
            duration_ms=1,
            fetch_method=FetchMethod.HTTP,
            retrieved_at=datetime.now(UTC),
            content_reference=reference,
        )


class Stage:
    @contextmanager
    def stream(self, reference):
        yield BytesIO(DATA)


class Store:
    def __init__(self):
        self.saved = 0
        self.processed = 0

    async def save(self, request: ContentProcessingRequest, source):
        self.saved += 1
        return SimpleNamespace(request=request, raw=request.fetch.content_reference, rendered=None)

    async def get(self, reference):
        return DATA

    async def save_processed(self, result: ContentProcessingResult):
        self.processed += 1
        return SimpleNamespace()


@pytest.mark.anyio
async def test_engine_orders_deduplicates_and_processes() -> None:
    high = source(uuid4(), "https://high.example/data", SourcePriority.HIGH)
    duplicate = source(uuid4(), "https://high.example/data#fragment")
    normal = source(uuid4(), "https://normal.example/data")
    fetcher = FakeFetcher(calls=[])
    store = Store()
    engine = ScrapingEngine(
        selector=HttpFirstSelection(http=fetcher),
        store=store,
        staging=Stage(),
        processor=ContentProcessor(),
        concurrency=2,
    )
    result = await engine.run(request((normal, high, duplicate)))
    assert result.status is ScrapingStatus.COMPLETED
    assert [item.source_id for item in result.fetch_results] == [high.source_id, normal.source_id]
    assert len(result.documents) == 2
    assert store.saved == 2 and store.processed == 2


@pytest.mark.anyio
async def test_engine_converts_adapter_fault_to_structured_failure() -> None:
    item = source(uuid4(), "https://failure.example/data")
    engine = ScrapingEngine(
        selector=HttpFirstSelection(http=FakeFetcher(fail=True)),
        store=Store(),
        staging=Stage(),
        processor=ContentProcessor(),
    )
    result = await engine.run(request((item,)))
    assert result.status is ScrapingStatus.FAILED
    assert result.errors
    assert result.fetch_results[0].error is not None


@pytest.mark.anyio
async def test_empty_mission_is_a_valid_no_documents_result() -> None:
    engine = ScrapingEngine(
        selector=HttpFirstSelection(http=FakeFetcher()),
        store=Store(),
        staging=Stage(),
        processor=ContentProcessor(),
    )
    result = await engine.run(request(()))
    assert result.status is ScrapingStatus.NO_DOCUMENTS
    assert result.statistics.sources_received == 0
