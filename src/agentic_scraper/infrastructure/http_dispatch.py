"""Bounded, single-hop resource dispatch."""

import asyncio
import logging
import math
import re
import sys
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpcore
import httpx
from pydantic import HttpUrl

from agentic_scraper.infrastructure.pinned import PeerError, PinnedTransport
from agentic_scraper.models.scraping import DocumentReference, FetchRequest
from agentic_scraper.models.scraping import ScrapingErrorCode as Code
from agentic_scraper.services.access import ROBOTS_LIMIT, AccessPolicyService
from agentic_scraper.services.access_limits import BudgetExceededError, StreamGuard
from agentic_scraper.services.robots import RobotsState

MEDIA = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "application/json",
        "text/plain",
        "text/csv",
        "application/pdf",
        "application/octet-stream",
    }
)
REDIRECTS = frozenset({301, 302, 303, 307, 308})
TRANSIENT = frozenset({408, 429, 502, 503, 504})
DENIED = frozenset({401, 403, 407, 451})


CHARSET_LIMIT = 64


class RetrievalError(RuntimeError):
    """Represent one stable failure without carrying the URL."""

    def __init__(self, code: Code, *, retryable: bool = False) -> None:
        """Keep only safe metadata."""
        super().__init__(code.value)
        self.code = code
        self.retryable = retryable


@dataclass
class Trace:
    """Per-call provenance."""

    url: HttpUrl
    chain: list[HttpUrl] = field(default_factory=list)
    status: int | None = None
    retries: int = 0
    size: int = 0
    mime: str | None = None
    charset: str | None = None
    location: str | None = None
    staged: Path | None = None


def retry_delay(value: str, minimum: float) -> float:
    """Use server delta or HTTP date without reducing the local floor."""
    try:
        if value.isascii() and value.isdecimal():
            seconds = float(value)
            return max(seconds if math.isfinite(seconds) else sys.float_info.max, minimum)
        return max((parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds(), minimum)
    except (ValueError, OverflowError, TypeError):
        return minimum


def metadata(response: httpx.Response, guard: StreamGuard) -> str:
    """Require identity coding and unambiguous size."""
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise RetrievalError(Code.UNSUPPORTED_CONTENT)
    if (
        "content-range" in response.headers
        or response.headers.get("transfer-encoding", "chunked").lower() != "chunked"
    ):
        raise RetrievalError(Code.INVALID_CONTENT)
    length = response.headers.get("content-length")
    if length is not None:
        if not re.fullmatch("[0-9]{1,20}", length) or "transfer-encoding" in response.headers:
            raise RetrievalError(Code.INVALID_CONTENT)
        if int(length) > min(guard.max_raw, guard.max_decoded):
            raise RetrievalError(Code.RESPONSE_TOO_LARGE)
    return str(response.headers.get("content-type", "")).partition(";")[0].strip().lower()


async def chunks(response: httpx.Response, guard: StreamGuard) -> AsyncIterator[bytes]:
    """Account raw identity bytes before exposing them to a consumer."""
    if response.is_stream_consumed:
        guard.consume(raw=len(response.content), decoded=len(response.content))
        yield response.content
    else:
        async for block in response.aiter_raw():
            guard.consume(raw=len(block), decoded=len(block))
            yield block
    length = response.headers.get("content-length")
    if length is not None and int(length) != guard.raw:
        raise RetrievalError(Code.INVALID_CONTENT)


async def save(
    response: httpx.Response, guard: StreamGuard, folder: Path, mime: str
) -> DocumentReference:
    """Close a private local file before publishing its opaque key."""
    with NamedTemporaryFile(dir=folder, delete=False, delete_on_close=False) as output:
        path = Path(output.name)
        try:
            async for block in chunks(response, guard):
                output.write(block)
            output.close()
            if not guard.raw or path.stat().st_size != guard.raw:  # noqa: ASYNC240 - local file metadata
                raise RetrievalError(Code.INVALID_CONTENT)  # noqa: TRY301 - cleanup boundary
            return DocumentReference(storage_key=path.name, size_bytes=guard.raw, content_type=mime)
        except BaseException:
            output.close()
            path.unlink(missing_ok=True)  # noqa: ASYNC240 - synchronous cancellation cleanup
            raise


class Dispatch:
    """Share one connection policy across rules and ordinary resources."""

    def __init__(
        self,
        service: AccessPolicyService,
        transport: Callable[[httpx.URL, str], httpx.AsyncBaseTransport] = PinnedTransport,
    ) -> None:
        """Inject only trusted test transports."""
        self.service = service
        self.transport = transport
        for name in ("httpx", "httpcore"):
            logger = logging.getLogger(name)
            if logger.getEffectiveLevel() < logging.WARNING:
                logger.setLevel(logging.WARNING)

    def client(self, url: HttpUrl, address: str) -> httpx.AsyncClient:
        """Bind one request to one fresh transport."""
        policy = self.service.policy
        timeout = httpx.Timeout(
            policy.timeout, connect=policy.connect_timeout, read=policy.read_timeout
        )
        target = httpx.URL(str(url))
        if (
            target.scheme != url.scheme
            or target.raw_host.decode("ascii") != (url.host or "").strip("[]")
            or (target.port or (443 if target.scheme == "https" else 80)) != url.port
            or target.userinfo
        ):
            raise RetrievalError(Code.SECURITY_BLOCKED)
        if target.raw_path != (url.path or "/").encode("ascii") + (
            b"?" + url.query.encode("ascii") if url.query is not None else b""
        ):
            raise RetrievalError(Code.SECURITY_BLOCKED)
        return httpx.AsyncClient(
            transport=self.transport(target, address),
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
            headers={"User-Agent": policy.agent, "Accept-Encoding": "identity"},
        )

    def cooldown(self, url: HttpUrl, response: httpx.Response) -> None:
        """Record server cooldowns before releasing the permit."""
        if (
            response.status_code == HTTPStatus.TOO_MANY_REQUESTS
            or "retry-after" in response.headers
        ):
            self.service.limiter.defer(
                (url.host or "").rstrip("."),
                retry_delay(response.headers.get("retry-after", ""), self.service.policy.interval),
            )

    async def page(
        self, trace: Trace, address: str, guard: StreamGuard, folder: Path
    ) -> DocumentReference | None:
        """Close every response before returning or changing target."""
        async with (
            self.client(trace.url, address) as client,
            client.stream("GET", str(trace.url)) as response,
        ):
            self.cooldown(trace.url, response)
            status = response.status_code
            if not HTTPStatus.CONTINUE <= status < 600:  # noqa: PLR2004 - HTTP status range
                raise RetrievalError(Code.INVALID_CONTENT)
            trace.status = status
            if status in REDIRECTS:
                if len(response.headers.get_list("location")) != 1:
                    raise RetrievalError(Code.SECURITY_BLOCKED)
                trace.location = response.headers.get("location")
                return None
            if status in DENIED:
                raise RetrievalError(Code.ACCESS_DENIED)
            if status != HTTPStatus.OK:
                raise RetrievalError(Code.HTTP_ERROR, retryable=status in TRANSIENT)
            mime = metadata(response, guard)
            if mime not in MEDIA:
                raise RetrievalError(Code.UNSUPPORTED_CONTENT)
            trace.mime = mime
            for item in str(response.headers.get("content-type", "")).split(";")[1:]:
                name, sep, value = item.partition("=")
                if name.strip().lower() == "charset":
                    label = value.strip().strip(chr(34)).strip()
                    trace.charset = (
                        label
                        if sep and label and len(label) <= CHARSET_LIMIT and not trace.charset
                        else "invalid"
                    )
            async with asyncio.timeout(max(0, guard.deadline - guard.mission.clock())):
                reference = await save(response, guard, folder, mime)
                trace.staged = folder / reference.storage_key
                return reference

    async def rules(  # noqa: PLR0911 - classified rules responses
        self, request: FetchRequest, address: str, guard: StreamGuard
    ) -> str | RobotsState:
        """Refuse every robots redirect and cap the parser input."""
        async with (
            self.client(request.url, address) as client,
            client.stream("GET", str(request.url)) as response,
        ):
            self.cooldown(request.url, response)
            if response.status_code in {404, 410}:
                return RobotsState.ABSENT
            if response.status_code in DENIED:
                return RobotsState.FORBIDDEN
            if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
                return RobotsState.LIMITED
            if response.status_code != HTTPStatus.OK:
                return RobotsState.UNREACHABLE
            if metadata(response, guard) != "text/plain":
                return RobotsState.INVALID
            data = bytearray()
            async for block in chunks(response, guard):
                if guard.raw > ROBOTS_LIMIT:
                    return RobotsState.INVALID
                data.extend(block)
            return data.decode("utf-8-sig")


class SecureRobots:
    """Bind an origin lookup to its mission using task-local provenance."""

    def __init__(self) -> None:
        """Initialize the provider before composing the service."""
        self.current: ContextVar[tuple[FetchRequest, Dispatch]] = ContextVar("dispatch")

    async def read(self, origin: str) -> str | RobotsState:
        """Skip only recursive interpretation for the fixed rules endpoint."""
        request, dispatch = self.current.get()
        rules = request.model_copy(update={"url": HttpUrl(origin + "/robots.txt")})
        async with dispatch.service.admit_robots(rules) as (decision, guard):
            if guard is None:
                return RobotsState.UNREACHABLE
            try:
                return await dispatch.rules(rules, decision.addresses[0], guard)
            except (
                RetrievalError,
                BudgetExceededError,
                httpx.HTTPError,
                httpx.InvalidURL,
                OSError,
                httpcore.NetworkError,
                httpcore.ProtocolError,
                httpcore.TimeoutException,
                PeerError,
            ):
                return RobotsState.UNREACHABLE
