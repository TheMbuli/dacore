"""Policy-controlled acquisition followed by isolated offline DOM rendering."""

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from agentic_scraper.infrastructure.browser_sandbox import OfflineSandbox, Renderer, RenderError
from agentic_scraper.infrastructure.httpx_fetcher import HTTPXFetcher
from agentic_scraper.models.access import BrowserPolicy
from agentic_scraper.models.scraping import (
    DocumentReference,
    FetchMethod,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapingError,
)
from agentic_scraper.models.scraping import ScrapingErrorCode as Code

LOG = logging.getLogger(__name__)


def persist(folder: Path, data: bytes) -> DocumentReference:
    """Publish a distinct private UTF-8 snapshot only after closing the file."""
    with NamedTemporaryFile(dir=folder, delete=False, prefix="dom-") as output:
        path = Path(output.name)
        try:
            output.write(data)
            output.close()
            return DocumentReference(
                storage_key=path.name, size_bytes=path.stat().st_size, content_type="text/html"
            )
        except BaseException:
            output.close()
            path.unlink(missing_ok=True)
            raise


def snapshot(folder: Path, source: FetchResult, limit: int) -> bytes:
    """Read only the bounded artifact produced by the trusted HTTP adapter."""
    ref = source.content_reference
    if not ref or source.content_type != "text/html":
        raise RenderError(Code.UNSUPPORTED_CONTENT)
    if ref.size_bytes > limit:
        raise RenderError(Code.RESPONSE_TOO_LARGE)
    with (folder / ref.storage_key).open("rb") as file:
        data = file.read(limit + 1)
    if not data.strip() or len(data) != ref.size_bytes:
        raise RenderError(Code.INVALID_CONTENT)
    data.decode("utf-8-sig")
    return data


def validate(data: bytes, maximum: int) -> None:
    """Treat the worker response as untrusted even after successful exit."""
    if len(data) > maximum:
        raise RenderError(Code.RESPONSE_TOO_LARGE)
    html = data.decode().strip().lower()
    if (
        not html.startswith(("<html", "<!doctype html"))
        or not html.endswith("</html>")
        or "captcha" in html
    ):
        raise RenderError(Code.INVALID_CONTENT)


class Crawl4AIFetcher:
    """Render one bounded snapshot per fresh sandbox with no browser egress."""

    def __init__(
        self, http: HTTPXFetcher, policy: BrowserPolicy, *, renderer: Renderer | None = None
    ) -> None:
        """Share mission admission and counters with the HTTP fetcher."""
        self.http = http
        self.policy = policy
        self.renderer = renderer or OfflineSandbox()

    async def render(self, source: FetchResult, maximum: int) -> DocumentReference:
        """Reserve global and final-origin browser capacity without holding a TCP permit."""
        limiter = self.http.dispatch.service.limiter
        host = (source.final_url.host if source.final_url else None) or ""
        host = host.rstrip(".")
        if limiter.rendering[host] >= limiter.policy.per_host or limiter.rendering.total() >= min(
            self.policy.max_pages,
            limiter.policy.concurrency,
            self.http.dispatch.service.guard.budget.max_concurrent_requests,
        ):
            raise RenderError(Code.BUDGET_EXHAUSTED)
        limiter.rendering[host] += 1
        try:
            data = snapshot(self.http.folder, source, maximum)
            rendered = await self.renderer.render(
                data, self.policy.model_copy(update={"max_html_bytes": maximum})
            )
            validate(rendered, maximum)
            if self.http.dispatch.service.guard.clock() >= self.http.dispatch.service.guard.end:
                raise RenderError(Code.BUDGET_EXHAUSTED)
            return persist(self.http.folder, rendered)
        finally:
            limiter.rendering[host] -= 1
            if not limiter.rendering[host]:
                del limiter.rendering[host]

    def preflight(self, remaining: float) -> None:
        """Refuse unprovisioned or expired missions before DNS or file creation."""
        if not self.policy.enabled:
            raise RenderError(Code.SECURITY_BLOCKED)
        if not self.renderer.available():
            raise RenderError(Code.BROWSER_UNAVAILABLE)
        if remaining <= 0:
            raise RenderError(Code.BUDGET_EXHAUSTED)

    async def fetch(self, request: FetchRequest) -> FetchResult:
        """Bound the full operation including preflight and cancellation cleanup."""
        start = monotonic()
        service = self.http.dispatch.service
        limit = min(
            self.policy.max_html_bytes,
            request.max_response_bytes,
            service.policy.max_decoded,
            service.policy.max_bytes,
            service.guard.budget.max_response_bytes,
        )
        remaining = min(
            request.timeout_seconds,
            service.policy.timeout,
            self.policy.total_seconds,
            service.guard.end - service.guard.clock(),
        )
        source = None
        reference = None
        code = None
        try:
            self.preflight(remaining)
            async with asyncio.timeout(remaining):
                source = await self.http.fetch(request)
                if source.status == FetchStatus.SUCCEEDED:
                    reference = await self.render(source, limit)
        except asyncio.CancelledError:
            LOG.info("browser cancelled fetch=%s source=%s", request.fetch_id, request.source_id)
            raise
        except TimeoutError:
            code = Code.TIMEOUT
        except RenderError as exc:
            code = exc.code
        except UnicodeError:
            code = Code.INVALID_CONTENT
        except (OSError, RuntimeError):
            code = Code.INTERNAL_ERROR
        finally:
            if source and source.content_reference and reference is None:
                (self.http.folder / source.content_reference.storage_key).unlink(missing_ok=True)
        return outcome(request, source, reference, code, int((monotonic() - start) * 1000))


def outcome(
    request: FetchRequest,
    source: FetchResult | None,
    reference: DocumentReference | None,
    code: Code | None,
    duration: int,
) -> FetchResult:
    """Keep original HTTP observations separate from derived bytes."""
    now = datetime.now(UTC)
    error = source.error if source else None
    status = source.status if source else FetchStatus.SKIPPED
    if code:
        status = FetchStatus.FAILED if source or code == Code.TIMEOUT else FetchStatus.SKIPPED
        error = ScrapingError(
            error_code=code,
            message=code.value,
            source_id=request.source_id,
            fetch_id=request.fetch_id,
            retryable=code in {Code.TIMEOUT, Code.INTERNAL_ERROR},
            occurred_at=now,
        )
    LOG.info(
        "browser fetch=%s source=%s status=%s ms=%d bytes=%d redirects=%d error=%s",
        request.fetch_id,
        request.source_id,
        status,
        duration,
        reference.size_bytes if reference else 0,
        len(source.redirect_chain) if source else 0,
        error.error_code if error else None,
    )
    return FetchResult(
        fetch_id=request.fetch_id,
        source_id=request.source_id,
        original_url=request.url,
        final_url=source.final_url if source else None,
        redirect_chain=source.redirect_chain if source else (),
        status=status,
        http_status=source.http_status if source else None,
        content_type=reference.content_type if reference else None,
        size_bytes=reference.size_bytes if reference else None,
        fetch_method=None if status == FetchStatus.SKIPPED else FetchMethod.BROWSER,
        retrieved_at=now,
        duration_ms=duration,
        initial_content_reference=source.content_reference if source and reference else None,
        content_reference=reference,
        error=error,
        warnings=("Offline rendered DOM. External resources blocked. Completeness unverified.",)
        if reference
        else (),
    )
