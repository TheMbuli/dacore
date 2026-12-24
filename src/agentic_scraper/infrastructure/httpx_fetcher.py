"""Bounded HTTPX retrieval with explicit per-hop admission."""

import asyncio
import logging
import ssl
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from urllib.parse import urldefrag, urljoin, urlsplit

import httpcore
import httpx
from pydantic import HttpUrl

from agentic_scraper.infrastructure.http_dispatch import (
    Dispatch,
    RetrievalError,
    SecureRobots,
    Trace,
)
from agentic_scraper.infrastructure.pinned import PeerError
from agentic_scraper.models.access import Reason, Status
from agentic_scraper.models.scraping import (
    UNVERIFIED_TYPE,
    DocumentReference,
    FetchMethod,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapingError,
)
from agentic_scraper.models.scraping import ScrapingErrorCode as Code
from agentic_scraper.services.access_limits import BudgetExceededError

LOG = logging.getLogger(__name__)


def redirect(trace: Trace, maximum: int) -> HttpUrl:
    """Accept only unambiguous, same-scheme and same-port hops."""
    raw = trace.location
    if (
        not raw
        or len(trace.chain) >= maximum
        or "\\" in raw
        or any(c.isspace() or not c.isprintable() for c in raw)
        or raw.startswith("///")
    ):
        raise RetrievalError(Code.SECURITY_BLOCKED)
    try:
        parts = urlsplit(raw)
        if (
            parts.username is not None
            or (parts.scheme and not parts.netloc)
            or (parts.netloc and parts.netloc.endswith(":"))
            or (raw.startswith("//") and not parts.netloc)
        ):
            raise ValueError  # noqa: TRY301 - invalid authority
        url = HttpUrl(urldefrag(urljoin(str(trace.url), raw)).url)
    except ValueError:
        raise RetrievalError(Code.SECURITY_BLOCKED) from None
    if (
        url.scheme != trace.url.scheme
        or url.port != trace.url.port
        or url in trace.chain
        or url == trace.url
    ):
        raise RetrievalError(Code.SECURITY_BLOCKED)
    return url


def failure(exc: Exception) -> RetrievalError:  # noqa: PLR0911 - error mapping
    """Classify exceptions without serializing their untrusted messages."""
    if isinstance(exc, RetrievalError):
        return exc
    if isinstance(exc, (TimeoutError, httpx.TimeoutException, httpcore.TimeoutException)):
        return RetrievalError(Code.TIMEOUT, retryable=True)
    if isinstance(exc, BudgetExceededError):
        return RetrievalError(Code.RESPONSE_TOO_LARGE)
    if isinstance(exc, (PeerError, ssl.SSLError, httpx.InvalidURL)):
        return RetrievalError(Code.SECURITY_BLOCKED)
    if isinstance(exc, (httpx.ConnectError, httpcore.ConnectError)) and isinstance(
        exc.__cause__, ssl.SSLError
    ):
        return RetrievalError(Code.SECURITY_BLOCKED)
    if isinstance(exc, (httpcore.NetworkError, httpx.NetworkError)):
        return RetrievalError(Code.NETWORK_ERROR, retryable=True)
    if isinstance(exc, (httpcore.ProtocolError, httpx.HTTPError, ValueError)):
        return RetrievalError(Code.INVALID_CONTENT)
    return RetrievalError(Code.INTERNAL_ERROR)


class HTTPXFetcher:
    """Persist authorized identity responses in a caller-owned private directory."""

    def __init__(self, dispatch: Dispatch, folder: Path) -> None:
        """Use an existing trusted directory for opaque local files."""
        self.dispatch = dispatch
        self.folder = folder

    async def hop(self, request: FetchRequest, trace: Trace) -> DocumentReference | None:
        """Reauthorize after every wait, redirect and retry."""
        service = self.dispatch.service
        current = request.model_copy(update={"url": trace.url})
        while True:
            async with service.admit(
                current, redirects=len(trace.chain), retries=trace.retries
            ) as (decision, guard):
                if guard is not None and decision.status == Status.CONDITIONAL:
                    try:
                        return await self.dispatch.page(
                            trace, decision.addresses[0], guard, self.folder
                        )
                    finally:
                        trace.size = guard.raw
                if decision.retry_after is None:
                    if decision.reason in {Reason.ROBOTS, Reason.FORBIDDEN}:
                        raise RetrievalError(Code.ROBOTS_DENIED)
                    if decision.reason == Reason.DNS:
                        raise RetrievalError(Code.NETWORK_ERROR, retryable=True)
                    if decision.reason == Reason.TIMEOUT:
                        raise RetrievalError(Code.TIMEOUT, retryable=True)
                    raise RetrievalError(
                        Code.SECURITY_BLOCKED,
                        retryable=decision.status in {Status.DEFERRED, Status.INCOMPLETE},
                    )
                delay = decision.retry_after
            await asyncio.sleep(delay)

    async def run(self, request: FetchRequest, trace: Trace) -> DocumentReference:
        """Keep retry and redirect counts across changes of origin."""
        service = self.dispatch.service
        while True:
            trace.status = trace.mime = trace.location = trace.charset = None
            trace.size = 0
            try:
                reference = await self.hop(request, trace)
            except (
                httpx.TransportError,
                httpcore.NetworkError,
                httpcore.TimeoutException,
                RetrievalError,
            ) as exc:
                if trace.staged is not None:
                    trace.staged.unlink(missing_ok=True)
                    trace.staged = None
                error = failure(exc)
                if not error.retryable or trace.retries >= service.guard.budget.max_retries:
                    raise error from None
                pause = max(
                    service.policy.interval * 2**trace.retries,
                    service.limiter.until.get((trace.url.host or "").rstrip("."), 0)
                    - service.limiter.clock(),
                )
                remaining = min(
                    request.timeout_seconds,
                    service.policy.timeout,
                    service.guard.end - service.guard.clock(),
                )
                if pause >= remaining:
                    raise error from None
                trace.retries += 1
                await asyncio.sleep(pause)
                continue
            if reference is not None:
                return reference
            target = redirect(trace, service.policy.max_redirects)
            if target == request.url:
                raise RetrievalError(Code.SECURITY_BLOCKED)
            trace.chain.append(target)
            trace.url = target

    async def fetch(self, request: FetchRequest) -> FetchResult:
        """Apply one absolute deadline and propagate task cancellation."""
        start = monotonic()
        service = self.dispatch.service
        trace = Trace(request.url)
        token = (
            service.robots.current.set((request, self.dispatch))
            if isinstance(service.robots, SecureRobots)
            else None
        )
        result = None
        error = None
        status = FetchStatus.SUCCEEDED
        try:
            remaining = min(
                service.policy.timeout,
                request.timeout_seconds,
                service.guard.end - service.guard.clock(),
            )
            async with asyncio.timeout(remaining):
                if remaining <= 0:
                    raise RetrievalError(Code.TIMEOUT)  # noqa: TRY301 - expired before dispatch
                result = await self.run(request, trace)
                trace.staged = None
        except asyncio.CancelledError:
            LOG.info("cancelled fetch=%s", request.fetch_id)
            raise
        except (
            RetrievalError,
            PeerError,
            httpx.HTTPError,
            httpx.InvalidURL,
            httpcore.NetworkError,
            httpcore.TimeoutException,
            httpcore.ProtocolError,
            TimeoutError,
            OSError,
            ValueError,
            BudgetExceededError,
        ) as exc:
            problem = failure(exc)
            status = (
                FetchStatus.SKIPPED
                if trace.status is None
                and problem.code in {Code.SECURITY_BLOCKED, Code.ROBOTS_DENIED}
                else FetchStatus.FAILED
            )
            error = ScrapingError(
                error_code=problem.code,
                message=problem.code.value,
                source_id=request.source_id,
                fetch_id=request.fetch_id,
                retryable=problem.retryable,
                occurred_at=datetime.now(UTC),
            )
        finally:
            if trace.staged is not None:
                trace.staged.unlink(missing_ok=True)
            if isinstance(service.robots, SecureRobots) and token is not None:
                service.robots.current.reset(token)
        duration = int((monotonic() - start) * 1000)
        LOG.info(
            "fetch=%s source=%s status=%s http=%s ms=%d bytes=%d hops=%d retries=%d error=%s",
            request.fetch_id,
            request.source_id,
            status,
            trace.status,
            duration,
            trace.size,
            len(trace.chain),
            trace.retries,
            error.error_code if error else None,
        )
        return FetchResult(
            fetch_id=request.fetch_id,
            source_id=request.source_id,
            original_url=request.url,
            final_url=trace.url if trace.status else None,
            redirect_chain=tuple(trace.chain),
            status=status,
            http_status=trace.status,
            content_type=trace.mime,
            declared_charset=trace.charset if result else None,
            size_bytes=trace.size if trace.status else None,
            duration_ms=duration,
            fetch_method=None if status == FetchStatus.SKIPPED else FetchMethod.HTTP,
            retrieved_at=datetime.now(UTC),
            content_reference=result,
            error=error,
            warnings=(UNVERIFIED_TYPE,) if result else (),
        )
