"""Offline-first preflight for untrusted resource locations."""

import asyncio
import logging
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from ipaddress import ip_address, ip_network
from typing import Protocol
from urllib.parse import urlsplit

from pydantic import HttpUrl

from agentic_scraper.models.access import AccessDecision, AccessPolicy, Reason, Status
from agentic_scraper.models.planning import CollectionConstraints, CollectionPlan
from agentic_scraper.models.scraping import FetchRequest
from agentic_scraper.services.access_limits import (
    BudgetExceededError,
    RateLimiter,
    ResourceGuard,
    StreamGuard,
)
from agentic_scraper.services.robots import RobotsState, permits


class DNSResolver(Protocol):
    """Return all A and AAAA answers or raise OSError."""

    async def resolve(self, host: str) -> tuple[str, ...]:
        """Resolve one absolute host."""
        ...


class RobotsProvider(Protocol):
    """Supply a bounded UTF-8 file or explicit retrieval status."""

    async def read(self, origin: str) -> str | RobotsState:
        """Use independently secured retrieval for this origin."""
        ...


IPV6 = 6
LABEL_LIMIT = 63
ROBOTS_LIMIT = 512000


def public(value: str) -> bool:
    """Conservatively reject special-use and embedded destinations."""
    address = ip_address(value)
    if address.version == IPV6:
        return (
            address in ip_network("2000::/3")
            and address not in ip_network("2002::/16")
            and address not in ip_network("3fff::/20")
            and address not in ip_network("2001::/23")
            and "%" not in value
            and address.is_global
        )
    return (
        address.is_global
        and not address.is_multicast
        and address not in ip_network("192.0.0.0/24")
        and str(address) != "168.63.129.16"
    )


def matches(host: str, domains: tuple[str, ...]) -> bool:
    """Use label boundaries for normalized ASCII hosts."""
    return any(host == d or host.endswith("." + d) for d in domains)


def restriction(
    url: HttpUrl, policy: AccessPolicy, plan: CollectionPlan | CollectionConstraints
) -> Reason | None:
    """Intersect system and plan scope before consulting external boundaries."""
    host = (url.host or "").rstrip(".")
    constraints = plan.collection_constraints if isinstance(plan, CollectionPlan) else plan
    user = constraints.user
    if (
        url.scheme not in policy.schemes
        or url.port not in policy.ports
        or url.username is not None
        or url.password is not None
        or (url.host or "").endswith("..")
        or not host
        or "%" in host
    ):
        return Reason.URL
    if matches(host, policy.blocked_domains + user.excluded_domains) or any(
        group and not matches(host, group)
        for group in (policy.allowed_domains, user.required_domains)
    ):
        return Reason.DOMAIN
    try:
        return None if public(host.strip("[]")) else Reason.NETWORK
    except ValueError:
        if matches(host, ("localhost", "internal", "local", "home.arpa", "localhost.localdomain")):
            return Reason.NETWORK
        if "." not in host or any(
            not label
            or len(label) > LABEL_LIMIT
            or label.startswith("-")
            or label.endswith("-")
            or not label.replace("-", "").isalnum()
            for label in host.split(".")
        ):
            return Reason.URL
        return None


class AccessPolicyService:
    """Coordinate one mission with a deployment-wide limiter."""

    def __init__(
        self,
        plan: CollectionPlan | CollectionConstraints,
        guard: ResourceGuard,
        limiter: RateLimiter,
        dns: DNSResolver,
        robots: RobotsProvider,
    ) -> None:
        """Bind trusted collaborators once."""
        self.request_id = plan.request_id if isinstance(plan, CollectionPlan) else None
        self.constraints = plan.collection_constraints if isinstance(plan, CollectionPlan) else plan
        self.guard = guard
        self.limiter = limiter
        self.policy = limiter.policy
        self.dns = dns
        self.robots = robots
        self.cache: dict[str, tuple[float, str | RobotsState]] = {}
        self.counts: Counter[Reason] = Counter()

    async def destinations(self, host: str) -> tuple[str, ...]:
        """Reject the whole answer set on any forbidden address."""
        literal = host.strip("[]")
        try:
            ip_address(literal)
        except ValueError:
            answers = await self.dns.resolve(host)
        else:
            answers = (literal,)
        if not answers:
            raise OSError
        return answers if all(public(item) for item in answers) else ()

    async def rules(self, origin: str, target: str) -> Reason:
        """Cache valid policies by origin using monotonic time."""
        now = self.limiter.clock()
        expiry, body = self.cache.get(origin, (now, ""))
        if expiry <= now:
            body = await self.robots.read(origin)
        if isinstance(body, RobotsState):
            if body != RobotsState.ABSENT:
                return Reason(body.value) if body != RobotsState.LIMITED else Reason.RATE
        elif len(body.encode()) > ROBOTS_LIMIT or not permits(body, self.policy.agent, target):
            return Reason.ROBOTS
        if expiry <= now:
            self.cache[origin] = (now + self.policy.robots_ttl, body)
        return Reason.READY

    async def inspect_target(self, url: HttpUrl) -> tuple[Reason, tuple[str, ...]]:
        """Check an ordinary target including crawler rules."""
        return await self._inspect(url, bootstrap=False)

    async def _inspect(  # noqa: PLR0911 - terminal policy outcomes
        self, url: HttpUrl, *, bootstrap: bool
    ) -> tuple[Reason, tuple[str, ...]]:
        """Bound each injected lookup and sanitize adapter failures."""
        if reason := restriction(url, self.policy, self.constraints):
            return reason, ()
        host = (url.host or "").rstrip(".")
        failure = Reason.DNS
        try:
            async with asyncio.timeout(self.policy.lookup_timeout):
                addresses = await self.destinations(host)
            if not addresses:
                return Reason.NETWORK, ()
            if bootstrap:
                return Reason.READY, addresses
            failure = Reason.UNREACHABLE
            parts = urlsplit(str(url))
            async with asyncio.timeout(self.policy.timeout):
                reason = await self.rules(
                    f"{parts.scheme}://{parts.netloc}",
                    parts.path + ("?" + parts.query if parts.query else ""),
                )
        except TimeoutError:
            return Reason.TIMEOUT, ()
        except OSError:
            return failure, ()
        except ValueError:
            return Reason.INVALID, ()
        return reason, addresses

    def decision(
        self,
        request: FetchRequest,
        reason: Reason,
        addresses: tuple[str, ...] = (),
        delay: float | None = None,
    ) -> AccessDecision:
        """Emit only opaque identifiers and stable reason labels."""
        status = Status.DENIED
        if reason == Reason.READY:
            status = Status.CONDITIONAL
        elif reason == Reason.RATE:
            status = Status.DEFERRED
        elif reason in {Reason.TIMEOUT, Reason.DNS, Reason.UNREACHABLE, Reason.INVALID}:
            status = Status.INCOMPLETE
        self.counts[reason] += 1
        logging.getLogger(__name__).info(
            "fetch=%s status=%s reason=%s", request.fetch_id, status, reason
        )
        return AccessDecision(
            request_id=request.request_id,
            source_id=request.source_id,
            fetch_id=request.fetch_id,
            status=status,
            reason=reason,
            evaluated_at=datetime.now(UTC),
            addresses=addresses,
            retry_after=delay,
        )

    @asynccontextmanager
    async def admit(
        self, request: FetchRequest, *, redirects: int = 0, retries: int = 0
    ) -> AsyncIterator[tuple[AccessDecision, StreamGuard | None]]:
        """Require robots evaluation for all ordinary operations."""
        async with self._reserve(request, redirects=redirects, retries=retries) as permit:
            yield permit

    @asynccontextmanager
    async def admit_robots(
        self, request: FetchRequest
    ) -> AsyncIterator[tuple[AccessDecision, StreamGuard | None]]:
        """Only bootstrap the fixed origin rules file."""
        if (
            request.url.path != "/robots.txt"
            or request.url.query is not None
            or request.url.fragment is not None
        ):
            yield self.decision(request, Reason.URL), None
            return
        async with self._reserve(request, bootstrap=True) as permit:
            yield permit

    @asynccontextmanager
    async def _reserve(  # noqa: PLR0911 - terminal admission outcomes
        self,
        request: FetchRequest,
        *,
        redirects: int = 0,
        retries: int = 0,
        bootstrap: bool = False,
    ) -> AsyncIterator[tuple[AccessDecision, StreamGuard | None]]:
        """Hold a conditional permit only for the lifetime of this context."""
        host = (request.url.host or "").rstrip(".")
        budget = self.guard.budget
        request_id_mismatch = self.request_id is not None and request.request_id != self.request_id
        if request_id_mismatch or not 0 <= redirects <= self.policy.max_redirects:
            yield self.decision(request, Reason.REDIRECT), None
            return
        remaining = min(request.timeout_seconds, self.guard.end - self.guard.clock())
        if remaining <= 0:
            yield self.decision(request, Reason.BUDGET), None
            return
        if (cooldown := self.limiter.until.get(host, 0) - self.limiter.clock()) > 0:
            yield self.decision(request, Reason.RATE, delay=cooldown), None
            return
        try:
            async with asyncio.timeout(remaining):
                reason, addresses = await self._inspect(request.url, bootstrap=bootstrap)
        except TimeoutError:
            yield self.decision(request, Reason.TIMEOUT), None
            return
        if reason == Reason.RATE:
            self.limiter.defer(host, self.policy.interval)
        if reason != Reason.READY:
            yield self.decision(request, reason), None
            return
        try:
            self.guard.check(request, retries, self.constraints.operational.max_pages)
        except BudgetExceededError:
            yield self.decision(request, Reason.BUDGET), None
            return
        with self.limiter.slot(host, budget.max_concurrent_requests) as delay:
            if delay is not None:
                yield self.decision(request, Reason.RATE, delay=delay), None
                return
            stream = self.guard.start(request, self.policy)
            yield self.decision(request, reason, addresses), stream
