"""Offline browser acquisition tests with real HTTP admission."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import HttpUrl, ValidationError

from agentic_scraper.infrastructure import browser_sandbox
from agentic_scraper.infrastructure.browser_sandbox import OfflineSandbox, RenderError, command
from agentic_scraper.infrastructure.crawl4ai_fetcher import Crawl4AIFetcher
from agentic_scraper.models.access import BrowserPolicy
from agentic_scraper.models.scraping import FetchMethod, FetchResult, FetchStatus
from agentic_scraper.models.scraping import ScrapingErrorCode as Code
from tests.integration.test_httpx_fetcher import build, job

if TYPE_CHECKING:
    from pathlib import Path

    from agentic_scraper.interfaces.fetcher import Fetcher
    from agentic_scraper.models.planning import PlanReady

STATIC = b"<html><body>Hello</body></html>"
DYNAMIC = b"<html><body><script>document.body.id='ok'</script></body></html>"


class Fixture:
    """Simulate only the isolated rendering boundary."""

    def __init__(self, output: bytes | Exception = STATIC) -> None:
        """Record independent contexts."""
        self.output = output
        self.calls: list[bytes] = []
        self.ready = True
        self.started = asyncio.Event()
        self.pause = False

    def available(self) -> bool:
        """Represent an externally provisioned image."""
        return self.ready

    async def render(self, html: bytes, policy: BrowserPolicy) -> bytes:
        """Suspend or fail without touching a network."""
        assert policy.enabled
        self.calls.append(html)
        self.started.set()
        if self.pause:
            await asyncio.Event().wait()
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def adapter(
    plan: PlanReady, folder: Path, worker: Fixture, html: bytes = STATIC
) -> Crawl4AIFetcher:
    """Use a real policy and HTTPX mock boundary."""
    http = build(
        plan,
        folder,
        lambda _: httpx.Response(200, content=html, headers={"content-type": "text/html"}),
    )
    return Crawl4AIFetcher(http, BrowserPolicy(enabled=True), renderer=worker)


@pytest.mark.parametrize("body", [STATIC, DYNAMIC])
def test_offline(plan_ready: PlanReady, tmp_path: Path, body: bytes) -> None:
    """Preserve input and rendered provenance independently."""
    dom = b'<html><body id="ok">Ready</body></html>'
    worker = Fixture(dom)
    browser = adapter(plan_ready, tmp_path, worker, body)
    fetcher: Fetcher = browser
    request = job(plan_ready)
    result = asyncio.run(fetcher.fetch(request))
    assert result.status == FetchStatus.SUCCEEDED
    assert result.fetch_method == FetchMethod.BROWSER
    assert result.fetch_id == request.fetch_id
    assert result.source_id == request.source_id
    assert result.original_url == request.url
    assert result.final_url == request.url
    assert result.http_status == httpx.codes.OK
    assert result.initial_content_reference
    assert result.content_reference
    assert (tmp_path / result.initial_content_reference.storage_key).read_bytes() == body
    assert (tmp_path / result.content_reference.storage_key).read_bytes() == dom
    assert worker.calls == [body]
    assert result.warnings
    assert browser.http.dispatch.service.guard.requests.total() == 1
    assert browser.http.dispatch.service.guard.downloaded.total() == len(body)
    assert FetchResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError, match="initial"):
        FetchResult.model_validate(
            result.model_dump() | {"content_reference": result.initial_content_reference}
        )


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (b"", Code.INVALID_CONTENT),
        (b"\\xff", Code.INVALID_CONTENT),
        (b"<html>captcha</html>", Code.INVALID_CONTENT),
        (b"x" * 101, Code.RESPONSE_TOO_LARGE),
        (RenderError(Code.SECURITY_BLOCKED), Code.SECURITY_BLOCKED),
        (TimeoutError(), Code.TIMEOUT),
        (OSError("token=sensitive"), Code.INTERNAL_ERROR),
        (RuntimeError("token=sensitive"), Code.INTERNAL_ERROR),
    ],
)
def test_failures(
    plan_ready: PlanReady,
    tmp_path: Path,
    value: bytes | Exception,
    code: Code,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Release browser permits on runtime and validation faults."""
    caplog.set_level(logging.INFO)
    browser = adapter(plan_ready, tmp_path, Fixture(value))
    result = asyncio.run(browser.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == code
    assert "sensitive" not in caplog.text
    assert not result.content_reference
    assert not result.initial_content_reference
    assert not list(tmp_path.iterdir())
    assert not browser.http.dispatch.service.limiter.rendering.total()


def test_preflight(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Keep deployment disabled by default and stop before DNS."""
    fake = Fixture()
    instance = adapter(plan_ready, tmp_path, fake)
    http = instance.http
    request = job(plan_ready)
    result = asyncio.run(Crawl4AIFetcher(http, BrowserPolicy()).fetch(request))
    assert result.status == FetchStatus.SKIPPED
    fake.ready = False
    result = asyncio.run(instance.fetch(request))
    assert result.error
    assert result.error.error_code == Code.BROWSER_UNAVAILABLE
    fake.ready = True
    private = request.model_copy(update={"url": HttpUrl("https://127.0.0.1/")})
    result = asyncio.run(instance.fetch(private))
    assert result.error
    assert not fake.calls
    assert not http.dispatch.service.guard.requests.total()
    http.dispatch.service.guard.end = 0
    result = asyncio.run(instance.fetch(request))
    assert result.error
    assert result.error.error_code == Code.BUDGET_EXHAUSTED


def test_cancellation(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Abort a live operation and release the slot and unpublished files."""

    async def run() -> None:
        worker = Fixture()
        worker.pause = True
        instance = adapter(plan_ready, tmp_path, worker)
        task = asyncio.create_task(instance.fetch(job(plan_ready)))
        await asyncio.wait_for(worker.started.wait(), 1)
        result = await instance.fetch(job(plan_ready))
        assert result.error
        assert result.error.error_code == Code.BUDGET_EXHAUSTED
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not instance.http.dispatch.service.limiter.rendering.total()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("media", "data", "reason"),
    [
        ("text/plain", STATIC, Code.UNSUPPORTED_CONTENT),
        ("text/html", bytes([255]), Code.INVALID_CONTENT),
        ("text/html", STATIC, Code.RESPONSE_TOO_LARGE),
    ],
)
def test_input(
    plan_ready: PlanReady, tmp_path: Path, media: str, data: bytes, reason: Code
) -> None:
    """Prevent rendering unsupported artifacts and oversize inputs."""
    http = build(
        plan_ready,
        tmp_path,
        lambda _: httpx.Response(200, content=data, headers={"Content-Type": media}),
    )
    worker = Fixture()
    browser = Crawl4AIFetcher(http, BrowserPolicy(enabled=True, max_html_bytes=10), renderer=worker)
    result = asyncio.run(browser.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == reason
    assert not worker.calls
    assert not list(tmp_path.iterdir())


def test_deadline(plan_ready: PlanReady, tmp_path: Path) -> None:
    """Apply a wall deadline while waiting for the worker."""
    worker = Fixture()
    worker.pause = True
    browser = adapter(plan_ready, tmp_path, worker)
    browser.policy = BrowserPolicy(enabled=True, total_seconds=0.05)
    result = asyncio.run(browser.fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == Code.TIMEOUT
    assert not list(tmp_path.iterdir())


def test_missing_image(
    plan_ready: PlanReady, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse unprovisioned Chromium before TCP."""
    monkeypatch.setattr(browser_sandbox, "ROOT", tmp_path)
    http = build(plan_ready, tmp_path, lambda _: pytest.fail("unexpected network"))
    result = asyncio.run(Crawl4AIFetcher(http, BrowserPolicy(enabled=True)).fetch(job(plan_ready)))
    assert result.error
    assert result.error.error_code == Code.BROWSER_UNAVAILABLE
    assert not list(tmp_path.iterdir())


def test_isolation() -> None:
    """Require offline disposable mounts and a fixed interpreter."""
    args = command()
    assert "--unshare-net" in args
    assert "--unshare-pid" in args
    assert "--clearenv" in args
    assert "--ro-bind" in args
    assert args[-1] == "/worker.py"


def test_browser_smoke() -> None:
    """Opt in only with a separately provisioned sandbox and a synthetic page."""
    if os.environ.get("RUN_OFFLINE_BROWSER") != "1":
        pytest.skip("requires a provisioned disposable image")
    sandbox = OfflineSandbox()
    assert sandbox.available()

    async def run() -> None:
        async with asyncio.timeout(15):
            result = await sandbox.render(DYNAMIC, BrowserPolicy(enabled=True))
            assert b'id="ok"' in result
            with pytest.raises(RenderError):
                await sandbox.render(
                    b'<script>location.href="https://blocked.invalid/"</script>',
                    BrowserPolicy(enabled=True),
                )

    asyncio.run(run())
