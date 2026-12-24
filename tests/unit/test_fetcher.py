"""Offline substitution tests for the retrieval port."""

import asyncio

import pytest

from agentic_scraper.interfaces import Fetcher, FetcherError
from agentic_scraper.models.scraping import (
    DocumentReference,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapingErrorCode,
)
from tests.fakes import FakeFetcher
from tests.unit.test_scraping_models import (
    FETCH_ID,
    REQUEST_ID,
    SOURCE_ID,
    make_error,
    make_failed_fetch,
    make_successful_fetch,
)


def operation() -> FetchRequest:
    """Build the bounded operation shared by both adapters."""
    return FetchRequest(
        fetch_id=FETCH_ID,
        request_id=REQUEST_ID,
        source_id=SOURCE_ID,
        url="https://example.org/data",
        timeout_seconds=1,
        max_response_bytes=100,
    )


async def retrieve(fetcher: Fetcher) -> FetchResult:
    """Require structural compatibility at the call boundary."""
    return await fetcher.fetch(request=operation())


@pytest.mark.parametrize(
    ("mime", "body"), [("text/html", b"<p>data</p>"), ("application/json", b"{}")]
)
def test_success(mime: str, body: bytes) -> None:
    """Reference fixture bytes and retain provenance across serialization."""
    ref = DocumentReference(storage_key="raw/example", size_bytes=len(body), content_type=mime)
    result = FetchResult.model_validate(
        make_successful_fetch().model_dump()
        | {"content_reference": ref, "content_type": mime, "size_bytes": len(body)}
    )
    with pytest.raises(ValueError, match="fixture"):
        FakeFetcher(result)
    fake = FakeFetcher(result, documents={ref.storage_key: body})
    actual = asyncio.run(retrieve(fake))
    assert fake.received_requests == (operation(),)
    assert actual == result
    assert FetchResult.model_validate_json(actual.model_dump_json()) == result
    assert fake.documents[ref.storage_key] == body


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (FetchStatus.FAILED, ScrapingErrorCode.TIMEOUT),
        (FetchStatus.FAILED, ScrapingErrorCode.NETWORK_ERROR),
        (FetchStatus.FAILED, ScrapingErrorCode.HTTP_ERROR),
        (FetchStatus.FAILED, ScrapingErrorCode.UNSUPPORTED_CONTENT),
        (FetchStatus.FAILED, ScrapingErrorCode.RESPONSE_TOO_LARGE),
        (FetchStatus.FAILED, ScrapingErrorCode.ACCESS_DENIED),
        (FetchStatus.SKIPPED, ScrapingErrorCode.SECURITY_BLOCKED),
        (FetchStatus.CANCELLED, ScrapingErrorCode.CANCELLED),
    ],
)
def test_outcome(status: FetchStatus, code: ScrapingErrorCode) -> None:
    """Replay terminal errors without fabricated content."""
    result = FetchResult.model_validate(
        make_failed_fetch(status=status).model_dump() | {"error": make_error(error_code=code)}
    )
    actual = asyncio.run(retrieve(FakeFetcher(result)))
    assert actual == result
    assert actual.content_reference is None


class OfflineFetcher:
    """Simulate a disconnected adapter."""

    async def fetch(self, request: FetchRequest) -> FetchResult:
        """Correlate a network failure with the caller."""
        return make_failed_fetch(fetch_id=request.fetch_id, source_id=request.source_id)


def test_substitution() -> None:
    """Run the same consumer against independent implementations."""
    assert asyncio.run(retrieve(OfflineFetcher())) == asyncio.run(
        retrieve(FakeFetcher(make_failed_fetch()))
    )


def test_wrong_source() -> None:
    """Reject unrelated results as contract violations."""
    fake = FakeFetcher(make_failed_fetch(source_id=REQUEST_ID))
    with pytest.raises(FetcherError):
        asyncio.run(retrieve(fake))


def test_cancellation() -> None:
    """Cancel an active call at its deterministic suspension point."""

    async def run() -> None:
        fake = FakeFetcher(make_failed_fetch())
        task = asyncio.create_task(retrieve(fake))
        await asyncio.sleep(0)
        assert fake.received_requests == (operation(),)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
