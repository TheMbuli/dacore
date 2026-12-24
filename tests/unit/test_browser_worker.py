"""Exercise the browser SDK boundary using controlled callbacks and pipes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_scraper.infrastructure import browser_worker as worker
from agentic_scraper.infrastructure.browser_sandbox import OfflineSandbox, RenderError
from agentic_scraper.models.access import BrowserPolicy
from agentic_scraper.models.scraping import ScrapingErrorCode as Code


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("success", 0),
        ("private", 2),
        ("external", 2),
        ("frame", 2),
        ("redirect", 2),
        ("popup", 2),
        ("download", 2),
        ("websocket", 2),
        ("pageerror", 4),
        ("timeout", 3),
        ("overflow", 5),
        ("crash", 2),
    ],
)
def test_sdk(  # noqa: PLR0915 - fixture and lifecycle assertions
    monkeypatch: pytest.MonkeyPatch, case: str, expected: int
) -> None:
    """Deny every secondary navigation, record security options and verify cleanup."""
    run_ms = 1000
    api = MagicMock()
    api.TimeoutError = TimeoutError
    crawl = MagicMock()
    crawl.BrowserConfig.side_effect = SimpleNamespace
    crawl.CrawlerRunConfig.side_effect = SimpleNamespace
    crawl.CrawlResult.side_effect = SimpleNamespace
    monkeypatch.setattr(worker, "import_module", lambda name: crawl if name == "crawl4ai" else api)
    driver = api.async_playwright.return_value.__aenter__.return_value
    browser = MagicMock(close=AsyncMock())
    driver.chromium.launch = AsyncMock(return_value=browser)
    context = MagicMock(close=AsyncMock(), route=AsyncMock(), route_web_socket=AsyncMock())
    browser.new_context = AsyncMock(return_value=context)
    target = MagicMock(
        url=worker.ORIGIN,
        content=AsyncMock(return_value="<html>rendered</html>"),
        close=AsyncMock(),
    )
    context.new_page = AsyncMock(return_value=target)
    context.pages = [target]
    doc = MagicMock(fulfill=AsyncMock(), abort=AsyncMock())
    doc.request.url = worker.ORIGIN
    doc.request.frame = target.main_frame
    doc.request.method = "GET"
    doc.request.is_navigation_request.return_value = True

    async def navigate(url: str, *, wait_until: str, timeout: int) -> None:  # noqa: ASYNC109 - SDK
        assert url == worker.ORIGIN
        assert wait_until == "load"
        assert timeout == run_ms
        route = context.route.await_args.args[1]
        await route(doc)
        if case == "timeout":
            raise TimeoutError
        if case == "crash":
            target.url = "about:blank"
        if case in {"private", "external", "frame", "redirect"}:
            extra = MagicMock(abort=AsyncMock(), fulfill=AsyncMock())
            extra.request.url = (
                "http://127.0.0.1/" if case == "private" else "https://other.invalid/"
            )
            await route(extra)
            extra.abort.assert_awaited_once()
            extra.fulfill.assert_not_awaited()
        if case in {"popup", "download", "websocket", "pageerror"}:
            events = dict(
                call.args for call in context.on.call_args_list + target.on.call_args_list
            )
            events["page" if case == "popup" else case](None)

    target.goto = navigate
    config = {
        "wait_until": "load",
        "navigation_seconds": 1,
        "max_html_bytes": 1 if case == "overflow" else 100,
    }
    status, body = asyncio.run(worker.render(config, "<p>safe fixture</p>"))
    assert status == expected
    assert body == (b"<html>rendered</html>" if not expected else b"")
    assert driver.chromium.launch.await_args.kwargs["chromium_sandbox"]
    assert browser.new_context.await_args.kwargs["offline"]
    assert browser.new_context.await_args.kwargs["service_workers"] == "block"
    assert (
        "default-src 'none'" in doc.fulfill.await_args.kwargs["headers"]["Content-Security-Policy"]
    )
    target.close.assert_awaited_once()
    browser.close.assert_awaited_once()
    context.close.assert_awaited_once()


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (0, None),
        (2, Code.SECURITY_BLOCKED),
        (3, Code.TIMEOUT),
        (4, Code.INVALID_CONTENT),
        (5, Code.RESPONSE_TOO_LARGE),
        (6, Code.BROWSER_UNAVAILABLE),
        (127, Code.INTERNAL_ERROR),
    ],
)
def test_ipc(monkeypatch: pytest.MonkeyPatch, status: int, code: Code | None) -> None:
    """Translate isolated process exits without exposing diagnostics."""
    process = MagicMock(wait=AsyncMock(return_value=status), returncode=status)
    process.stdin.drain = AsyncMock()
    process.stdout.read = AsyncMock(side_effect=[b"html", b""])
    launch = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(OfflineSandbox, "available", lambda _: True)
    policy = BrowserPolicy(enabled=True)
    runner = OfflineSandbox()
    if code:
        with pytest.raises(RenderError) as raised:
            asyncio.run(runner.render(b"input", policy))
        assert raised.value.code == code
    else:
        assert asyncio.run(runner.render(b"input", policy)) == b"html"
    assert launch.await_args
    assert launch.await_args.kwargs["env"] == {}
    assert b"input" not in launch.await_args.args
    process.stdin.close.assert_called_once()
    process.wait.assert_awaited_once()


def test_oversize(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill and reap the supervisor before returning an output limit error."""
    process = MagicMock(wait=AsyncMock(return_value=0), returncode=None)
    process.stdin.drain = AsyncMock()
    process.stdout.read = AsyncMock(side_effect=[b"too long", b"left", b""])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    monkeypatch.setattr(OfflineSandbox, "available", lambda _: True)
    with pytest.raises(RenderError) as exc:
        asyncio.run(OfflineSandbox().render(b"x", BrowserPolicy(enabled=True, max_html_bytes=1)))
    assert exc.value.code == Code.RESPONSE_TOO_LARGE
    process.kill.assert_called_once()
    process.wait.assert_awaited_once()


def test_no_worker() -> None:
    """Refuse direct worker use in the backend."""
    expected = 2
    assert worker.main() == expected
    with pytest.raises(RenderError):
        asyncio.run(OfflineSandbox().render(b"x", BrowserPolicy()))
