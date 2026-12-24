"""Private worker entrypoint inside the disposable browser root only."""

import asyncio
import json
import os
import socket
import sys
from contextlib import AsyncExitStack
from importlib import import_module
from pathlib import Path
from typing import Any

ORIGIN = "https://snapshot.invalid/"
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "base-uri 'none'; form-action 'none'; frame-src 'none'; connect-src 'none'; "
    "worker-src 'none'; object-src 'none'; sandbox allow-scripts"
)


async def navigate(context: Any, html: str, run: Any) -> tuple[int, bytes]:  # noqa: ANN401 - isolated optional SDK
    """Fulfill only the initial document, then refuse every other request."""
    page = await context.new_page()
    served = False
    errors: list[int] = []

    async def intercept(route: Any) -> None:  # noqa: ANN401 - Playwright callback
        nonlocal served
        request = route.request
        if (
            not served
            and request.url == ORIGIN
            and request.method == "GET"
            and request.frame == page.main_frame
            and request.is_navigation_request()
        ):
            served = True
            await route.fulfill(
                status=200,
                headers={
                    "Content-Security-Policy": CSP,
                    "Content-Type": "text/html; charset=utf-8",
                },
                body=html,
            )
        else:
            if not errors:
                errors.append(2)
            await route.abort()

    context.on("page", lambda _: errors.append(2))
    page.on("download", lambda _: errors.append(2))
    page.on("websocket", lambda _: errors.append(2))
    page.on("pageerror", lambda _: errors.append(4))
    await context.route("**/*", intercept)
    await context.route_web_socket("**/*", lambda ws: ws.close())
    try:
        await page.goto(ORIGIN, wait_until=run.wait_until, timeout=run.page_timeout)
        if not served or page.url != ORIGIN or len(context.pages) != 1:
            return 2, b""
        dom = await page.content()
        if errors:
            return errors[0], b""
        return 0, dom.encode()
    finally:
        await page.close()


async def render(config: dict[str, Any], html: str) -> tuple[int, bytes]:
    """Use Crawl4AI configuration and result types with explicit Playwright ownership."""
    crawl = import_module("crawl4ai")
    api = import_module("playwright.async_api")
    browser_config = crawl.BrowserConfig(
        browser_type="chromium",
        headless=True,
        ignore_https_errors=False,
        java_script_enabled=True,
        verbose=False,
    )
    run = crawl.CrawlerRunConfig(
        wait_until=config["wait_until"],
        page_timeout=max(1, int(config["navigation_seconds"] * 1000)),
        cache_mode=crawl.CacheMode.BYPASS,
        verbose=False,
    )
    async with AsyncExitStack() as stack:
        driver = await stack.enter_async_context(api.async_playwright())
        browser = await driver.chromium.launch(
            headless=browser_config.headless,
            chromium_sandbox=True,
            args=[
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-sync",
                "--disable-quic",
            ],
        )
        stack.push_async_callback(browser.close)
        context = await browser.new_context(
            accept_downloads=False,
            service_workers="block",
            offline=True,
            ignore_https_errors=False,
            java_script_enabled=browser_config.java_script_enabled,
            permissions=[],
        )
        stack.push_async_callback(context.close)
        try:
            status, body = await navigate(context, html, run)
        except api.TimeoutError:
            return 3, b""
        if status:
            return status, b""
        if len(body) > config["max_html_bytes"]:
            return 5, b""
        result = crawl.CrawlResult(url=ORIGIN, html=body.decode(), success=True)
        return 0, result.html.encode()


def main() -> int:
    """Reject unsandboxed use and reserve stdout exclusively for the output."""
    if (
        Path(__file__) != Path("/worker.py")
        or os.getuid() == 0
        or any(name != "lo" for _, name in socket.if_nameindex())
    ):
        return 2
    config = json.loads(sys.stdin.buffer.readline())
    body = sys.stdin.buffer.read(config["max_html_bytes"] + 1)
    if len(body) > config["max_html_bytes"]:
        return 5
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as pipe, Path(os.devnull).open("wb") as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())
        try:
            status, data = asyncio.run(render(config, body.decode()))
        except ImportError:
            return 6
        except UnicodeError:
            return 4
        pipe.write(data)
        return status


if __name__ == "__main__":
    sys.exit(main())
