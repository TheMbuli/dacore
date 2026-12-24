"""Single-dispatch HTTP/1.1 transport with pre-TLS peer checks."""

import asyncio
import socket
import ssl
from collections.abc import AsyncIterator, Iterable
from ipaddress import ip_address

import httpcore
import httpx

from agentic_scraper.services.access import public


class SystemResolver:
    """Resolve absolute DNS names using the event loop."""

    async def resolve(self, host: str) -> tuple[str, ...]:
        """Return all distinct system stream addresses."""
        records = await asyncio.get_running_loop().getaddrinfo(
            host.rstrip(".") + ".", None, type=socket.SOCK_STREAM
        )
        return tuple(dict.fromkeys(str(record[4][0]) for record in records))


type Option = tuple[int, int, int] | tuple[int, int, bytes | bytearray] | tuple[int, int, None, int]


class PeerError(RuntimeError):
    """Reject a mismatched destination before application data."""


class PinnedBackend(httpcore.AsyncNetworkBackend):
    """Keep the logical authority in the pool for Host, SNI and verification."""

    def __init__(self, url: httpx.URL, address: str, backend: httpcore.AsyncNetworkBackend) -> None:
        """Bind exactly one authorized endpoint."""
        self.url = url
        self.address = address
        self.backend = backend

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore signature
        local_address: str | None = None,
        socket_options: Iterable[Option] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Dial only a numeric destination and verify the kernel peer before TLS."""
        expected = self.url.port or (443 if self.url.scheme == "https" else 80)
        if (
            host != self.url.raw_host.decode("ascii")
            or port != expected
            or not public(self.address)
        ):
            raise PeerError
        stream = await self.backend.connect_tcp(
            self.address, port, timeout, local_address, socket_options
        )
        peer = stream.get_extra_info("server_addr")
        if not isinstance(peer, tuple) or peer[:2] != (str(ip_address(self.address)), port):
            await stream.aclose()
            raise PeerError
        return stream


class Body(httpx.AsyncByteStream):
    """Transfer ownership of the core response to HTTPX."""

    def __init__(self, response: httpcore.Response) -> None:
        """Wrap a streaming response."""
        self.response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Pass raw response chunks through."""
        async for chunk in self.response.aiter_stream():
            yield chunk

    async def aclose(self) -> None:
        """Release the underlying connection."""
        await self.response.aclose()


class PinnedTransport(httpx.AsyncBaseTransport):
    """One isolated pool per permission to prevent stale peer reuse."""

    def __init__(self, url: httpx.URL, address: str) -> None:
        """Disable retries, proxies and idle connections."""
        self.pool = httpcore.AsyncConnectionPool(
            network_backend=PinnedBackend(url, address, httpcore.AnyIOBackend()),
            ssl_context=ssl.create_default_context(),
            max_connections=1,
            max_keepalive_connections=0,
            retries=0,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Forward only the timeout extension and preserve the raw request target."""
        url = request.url
        core = httpcore.Request(
            method="GET",
            url=httpcore.URL(
                scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=url.raw_path
            ),
            headers=request.headers.raw,
            extensions={"timeout": request.extensions["timeout"]},
        )
        response = await self.pool.handle_async_request(core)
        return httpx.Response(response.status, headers=response.headers, stream=Body(response))

    async def aclose(self) -> None:
        """Close this dispatch pool."""
        await self.pool.aclose()
