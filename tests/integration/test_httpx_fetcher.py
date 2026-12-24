"""Offline HTTP retrieval scenarios."""

import asyncio
import logging
import ssl
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpcore
import httpx
import pytest
from pydantic import HttpUrl

from agentic_scraper.infrastructure.http_dispatch import Dispatch, SecureRobots
from agentic_scraper.infrastructure.httpx_fetcher import HTTPXFetcher
from agentic_scraper.infrastructure.pinned import (
    PeerError,
    PinnedBackend,
    PinnedTransport,
    SystemResolver,
)
from agentic_scraper.models.access import AccessPolicy
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.scraping import FetchRequest, FetchStatus
from agentic_scraper.models.scraping import ScrapingErrorCode as Code
from tests.integration.test_access import Boundary, service
from tests.unit.test_fetcher import operation

if TYPE_CHECKING:
    from agentic_scraper.interfaces.fetcher import Fetcher


def job(plan: PlanReady) -> FetchRequest:
    """Correlate the request with this mission."""
    return operation().model_copy(
        update={"request_id": plan.plan.request_id, "timeout_seconds": 3.0}
    )


def build(
    plan: PlanReady, folder: Path, handler: Callable[[httpx.Request], httpx.Response]
) -> HTTPXFetcher:
    """Compose isolated policies and an injected boundary."""
    app = service(plan, Boundary(), AccessPolicy(max_redirects=2, interval=0.001))
    app.limiter.clock = monotonic
    app.guard.budget = app.guard.budget.model_copy(update={"max_retries": 0})
    return HTTPXFetcher(Dispatch(app, lambda _url, _ip: httpx.MockTransport(handler)), folder)


@pytest.mark.parametrize(
    "mime",
    [
        "text/html",
        "text/plain",
        "application/json",
        "application/pdf",
        "text/csv",
        "application/octet-stream",
    ],
)
def test_saved(plan_ready: PlanReady, tmp_path: Path, mime: str) -> None:
    """Read the actual referenced file and assert correlation."""

    def respond(request: httpx.Request) -> httpx.Response:
        assert "cookie" not in request.headers
        return httpx.Response(
            200, headers={"Content-Type": mime + "; charset=utf-8"}, content=b"test"
        )

    adapter: Fetcher = build(plan_ready, tmp_path, respond)
    request = job(plan_ready)
    result = asyncio.run(adapter.fetch(request))
    assert result.status == FetchStatus.SUCCEEDED
    assert result.content_reference
    assert (tmp_path / result.content_reference.storage_key).read_bytes() == b"test"
    assert result.fetch_id == request.fetch_id
    assert result.original_url == result.final_url == request.url
    assert result.content_type == mime


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (403, Code.ACCESS_DENIED),
        (401, Code.ACCESS_DENIED),
        (404, Code.HTTP_ERROR),
        (429, Code.HTTP_ERROR),
        (503, Code.HTTP_ERROR),
        (204, Code.HTTP_ERROR),
    ],
)
def test_http_errors(plan_ready: PlanReady, tmp_path: Path, status: int, code: Code) -> None:
    """Only issue a single request under a zero-retry budget."""
    adapter = build(
        plan_ready, tmp_path, lambda _: httpx.Response(status, headers={"Retry-After": "30"})
    )
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == code
    assert result.http_status == status
    assert adapter.dispatch.service.guard.requests.total() == 1
    assert not list(tmp_path.iterdir())


def test_loopback_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise a real local peer mismatch without emitting TLS or HTTP bytes."""

    async def run() -> None:
        received: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()

        async def record(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            received.set_result(await reader.read(1))
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(record, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = httpcore.AnyIOBackend()
            dial = backend.connect_tcp

            async def misroute(host: str, port: int, *_args: object) -> httpcore.AsyncNetworkStream:
                assert host == "8.8.8.8"
                return await dial("127.0.0.1", port, timeout=1)

            monkeypatch.setattr(backend, "connect_tcp", misroute)
            backend_pin = PinnedBackend(
                httpx.URL(f"https://example.org:{port}"), "8.8.8.8", backend
            )
            with pytest.raises(PeerError):
                await backend_pin.connect_tcp("example.org", port)
            assert await asyncio.wait_for(received, 1) == b""

    asyncio.run(run())


def test_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve an absolute host and retain distinct addresses without real DNS."""

    async def run() -> None:
        lookup = AsyncMock(return_value=[(0, 0, 0, "", ("8.8.8.8", 0))] * 2)
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
        assert await SystemResolver().resolve("example.org") == ("8.8.8.8",)
        assert lookup.await_args is not None
        assert lookup.await_args.args[0] == "example.org."

    asyncio.run(run())


def test_secrets(plan_ready: PlanReady, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Record correlation while suppressing query strings, cookies and raw failures."""
    caplog.set_level(logging.INFO)
    adapter = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(403, headers={"Set-Cookie": "session=classified"}),
    )
    request = job(plan_ready).model_copy(
        update={"url": HttpUrl("https://example.org/data?token=privatevalue")}
    )
    result = asyncio.run(adapter.fetch(request))
    assert str(request.fetch_id) in caplog.text
    assert "privatevalue" not in caplog.text
    assert "classified" not in caplog.text
    assert result.error
    assert "privatevalue" not in result.error.message


@pytest.mark.parametrize(
    "error",
    [
        PeerError(),
        ssl.SSLError(),
        httpcore.ReadTimeout(),
        httpcore.ConnectError(),
        httpx.InvalidURL("bad"),
    ],
)
def test_boundaries(plan_ready: PlanReady, tmp_path: Path, error: Exception) -> None:
    """Fail closed on core and TLS faults."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise error

    adapter = build(plan_ready, tmp_path, handler)
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert not adapter.dispatch.service.limiter.active.total()


def test_no_redirect_budget(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Use the default system ban on redirects."""
    adapter = build(
        plan_ready, tmp_path, lambda _: httpx.Response(302, headers={"Location": "/next"})
    )
    adapter.dispatch.service.policy = AccessPolicy()
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert adapter.dispatch.service.guard.requests.total() == 1


def test_dns_denial(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Return a sanitized DNS failure before dispatch."""
    adapter = build(plan_ready, tmp_path, lambda _: pytest.fail("unexpected call"))
    adapter.dispatch.service.dns = Boundary(answers=())
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == Code.NETWORK_ERROR
    assert result.error.retryable


class Stall(httpx.AsyncByteStream):
    """Pause a response until an actual task cancellation."""

    def __init__(self) -> None:
        """Track response lifetime."""
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Suspend after the first portion."""
        yield b"first"
        self.started.set()
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        """Observe context cleanup."""
        self.closed = True


def test_concurrency(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Hold a real response open while a second call waits for the same host."""

    async def run() -> None:
        stream = Stall()
        adapter = build(
            plan_ready,
            tmp_path,
            lambda _: httpx.Response(200, stream=stream, headers={"Content-Type": "text/plain"}),
        )
        first = asyncio.create_task(adapter.fetch(job(plan_ready)))
        await asyncio.wait_for(stream.started.wait(), 1)
        other = job(plan_ready).model_copy(update={"timeout_seconds": 0.01})
        result = await adapter.fetch(other)
        assert result.error
        assert result.error.error_code == Code.TIMEOUT
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert stream.closed
        assert not adapter.dispatch.service.limiter.active.total()

    asyncio.run(run())
    assert not list(tmp_path.iterdir())


def test_cooldown(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Respect a delay extending past the request deadline."""
    adapter = build(
        plan_ready, tmp_path, lambda _: httpx.Response(429, headers={"Retry-After": "60"})
    )
    guard = adapter.dispatch.service.guard
    guard.budget = guard.budget.model_copy(update={"max_retries": 1})
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.http_status == httpx.codes.TOO_MANY_REQUESTS
    assert guard.requests.total() == 1


def test_forbidden(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Never construct a transport for a restricted initial URL."""
    adapter = build(plan_ready, tmp_path, lambda _: pytest.fail("unexpected request"))
    request = job(plan_ready).model_copy(update={"url": HttpUrl("https://127.0.0.1/")})
    result = asyncio.run(adapter.fetch(request))
    assert result.status == FetchStatus.SKIPPED
    assert not adapter.dispatch.service.guard.requests.total()


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"Content-Type": "image/svg+xml"}, b"x"),
        ({"Content-Type": "text/plain", "Content-Range": "bytes 0-0/2"}, b"x"),
        ({"Content-Type": "text/plain", "Content-Length": "3"}, b"x"),
        ({"Content-Type": "text/plain", "Content-Encoding": "gzip"}, b"x"),
        ({"Content-Type": "text/plain"}, b""),
        ({"Content-Type": "text/plain"}, b"x" * 101),
        ({}, b"x"),
    ],
)
def test_bad_body(
    plan_ready: PlanReady, tmp_path: Path, headers: dict[str, str], body: bytes
) -> None:
    """Reject unsafe content and remove partial writes."""
    adapter = build(
        plan_ready, tmp_path, lambda _: httpx.Response(200, headers=headers, content=body)
    )
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "location",
    [
        "http://example.org/",
        "https://127.0.0.1/",
        "/data",
        "https://evil:secret@example.org",
        "///evil",
        "/next",
    ],
)
def test_redirect(plan_ready: PlanReady, tmp_path: Path, location: str) -> None:
    """Follow only a safe relative redirect after a fresh decision."""
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        if len(calls) == 1:
            return httpx.Response(302, headers={"Location": location, "Set-Cookie": "private=1"})
        assert "cookie" not in request.headers
        return httpx.Response(200, text="yes")

    result = asyncio.run(build(plan_ready, tmp_path, respond).fetch(job(plan_ready)))
    if location == "/next":
        assert result.content_reference
        assert result.redirect_chain == (result.final_url,)
    else:
        assert result.error
        assert len(calls) == 1


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout, httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError]
)
def test_fault(plan_ready: PlanReady, tmp_path: Path, error: type[httpx.HTTPError]) -> None:
    """Sanitize untrusted transport messages."""

    def respond(request: httpx.Request) -> httpx.Response:
        raise error(str(request.url) + "secret")

    result = asyncio.run(build(plan_ready, tmp_path, respond).fetch(job(plan_ready)))
    assert result.error
    assert "secret" not in result.error.message


def test_rebinding(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Drop a changed answer before the second connection."""
    fake = Boundary()
    app = service(plan_ready, fake, AccessPolicy(max_redirects=1, interval=0.001))

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/data"
        fake.answers = ("127.0.0.1",)
        return httpx.Response(302, headers={"Location": "/next"})

    adapter = HTTPXFetcher(Dispatch(app, lambda _url, _ip: httpx.MockTransport(respond)), tmp_path)
    app.limiter.clock = monotonic
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == Code.SECURITY_BLOCKED
    assert app.guard.requests.total() == 1


def test_rules(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Use the same dispatch for the bootstrap endpoint."""
    adapter = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(200, text="User-agent: *\nDisallow: /data"),
    )
    adapter.dispatch.service.robots = SecureRobots()
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == Code.ROBOTS_DENIED
    assert adapter.dispatch.service.guard.requests.total() == 1


class Interrupted(httpx.AsyncByteStream):
    """Interrupt after a bounded first chunk."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Expose a real suspension point."""
        yield b"one"
        raise asyncio.CancelledError


def test_cancel(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Release permits and remove unfinished files."""
    adapter = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(200, stream=Interrupted(), headers={"Content-Type": "text/plain"}),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(adapter.fetch(job(plan_ready)))
    assert not list(tmp_path.iterdir())
    assert not adapter.dispatch.service.limiter.active.total()


def test_peer() -> None:
    """Reject missing peer evidence on the actual backend boundary."""
    pin = PinnedBackend(httpx.URL("https://example.org"), "8.8.8.8", httpcore.AsyncMockBackend([]))
    with pytest.raises(PeerError):
        asyncio.run(pin.connect_tcp("example.org", 443))
    with pytest.raises(PeerError):
        asyncio.run(pin.connect_tcp("evil.org", 443))


def test_core(plan_ready: PlanReady, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real HTTP/1.1 pool through a synthetic socket with peer evidence."""

    def peer(_stream: httpcore.AsyncMockStream, key: str) -> object:
        return ("8.8.8.8", 80) if key == "server_addr" else None

    monkeypatch.setattr(httpcore.AsyncMockStream, "get_extra_info", peer)
    backend = httpcore.AsyncMockBackend(
        [b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nok"]
    )
    monkeypatch.setattr(httpcore, "AnyIOBackend", lambda: backend)
    app = service(plan_ready, Boundary(), AccessPolicy(schemes=("http",), ports=(80,)))
    adapter = HTTPXFetcher(Dispatch(app, PinnedTransport), tmp_path)
    request = job(plan_ready).model_copy(update={"url": HttpUrl("http://example.org/data")})
    result = asyncio.run(adapter.fetch(request))
    assert result.content_reference
    assert (tmp_path / result.content_reference.storage_key).read_bytes() == b"ok"


def test_retry(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Charge a transient retry and honor a subsequent success."""
    responses = iter([httpx.Response(503), httpx.Response(200, text="done")])
    adapter = build(plan_ready, tmp_path, lambda _: next(responses))
    guard = adapter.dispatch.service.guard
    guard.budget = guard.budget.model_copy(update={"max_retries": 1})
    assert asyncio.run(adapter.fetch(job(plan_ready))).content_reference
    assert guard.requests.total() == len([503, 200])


@pytest.mark.parametrize(
    ("status", "allowed"),
    [(404, True), (410, True), (403, False), (429, False), (503, False), (302, False)],
)
def test_bootstrap(plan_ready: PlanReady, tmp_path: Path, status: int, allowed: bool) -> None:  # noqa: FBT001 - pytest
    """Enforce restrictive rules retrieval even on redirects."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(status)
        return httpx.Response(200, text="ok")

    adapter = build(plan_ready, tmp_path, handler)
    adapter.dispatch.service.robots = SecureRobots()
    result = asyncio.run(adapter.fetch(job(plan_ready)))
    assert bool(result.content_reference) == allowed


class Blocks(httpx.AsyncByteStream):
    """Supply an undeclared body across multiple reads."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Stop before reading a forbidden third block."""
        yield b"x" * 60
        yield b"y" * 60
        pytest.fail("read past guard")


def test_incremental(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Abort when the second chunk exceeds the mission total."""
    adapter = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(200, stream=Blocks(), headers={"Content-Type": "text/plain"}),
    )
    guard = adapter.dispatch.service.guard
    request = job(plan_ready).model_copy(update={"max_response_bytes": 200})
    guard.downloaded[request.source_id] = guard.budget.max_total_download_bytes - 100
    result = asyncio.run(adapter.fetch(request))
    assert result.error
    assert result.error.error_code == Code.RESPONSE_TOO_LARGE
    assert not list(tmp_path.iterdir())
