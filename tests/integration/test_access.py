"""Deterministic access checks without network I/O."""

import asyncio
from dataclasses import dataclass

import pytest
from pydantic import HttpUrl

from agentic_scraper.models.access import AccessPolicy, Reason, Status
from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.scraping import SourceScrapingLimits
from agentic_scraper.services.access import AccessPolicyService, public
from agentic_scraper.services.access_limits import BudgetExceededError, RateLimiter, ResourceGuard
from agentic_scraper.services.robots import RobotsState, permits
from tests.unit.test_fetcher import operation
from tests.unit.test_scraping_models import make_budget


@dataclass
class Boundary:
    """Inject controlled answers and monotonic time."""

    now: float = 0
    answers: tuple[str, ...] = ("8.8.8.8", "2606:4700:4700::1111")
    body: str | RobotsState = RobotsState.ABSENT
    reads: int = 0

    def clock(self) -> float:
        """Return virtual seconds."""
        return self.now

    async def resolve(self, host: str) -> tuple[str, ...]:
        """Simulate failures and mixed records."""
        if host == "slow.org":
            raise TimeoutError
        return self.answers

    async def read(self, origin: str) -> str | RobotsState:
        """Count origin reads."""
        assert origin.startswith(("http://", "https://"))
        self.reads += 1
        return self.body


def service(
    plan: PlanReady, fake: Boundary, policy: AccessPolicy | None = None
) -> AccessPolicyService:
    """Compose a mission."""
    return AccessPolicyService(
        plan.plan,
        ResourceGuard(make_budget(), fake.clock),
        RateLimiter(policy or AccessPolicy(), fake.clock),
        fake,
        fake,
    )


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "169.254.169.254",
        "::",
        "::1",
        "ff02::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "192.0.2.1",
        "100.64.0.1",
        "10.0.0.1",
        "224.0.0.1",
        "168.63.129.16",
        "2002::1",
    ],
)
def test_network(address: str) -> None:
    """Reject special addresses."""
    assert not public(address)


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://example.org", Reason.READY),
        ("http://sub.example.org", Reason.READY),
        ("https://badexample.org", Reason.DOMAIN),
        ("https://x.bad.example.org", Reason.DOMAIN),
        ("https://example.org:8080", Reason.URL),
        ("https://user:pass@example.org", Reason.URL),
        ("https://bücher.de", Reason.READY),
        ("https://localhost", Reason.DOMAIN),
        ("https://slow.org", Reason.TIMEOUT),
        ("https://example.org./private", Reason.ROBOTS),
    ],
)
def test_scope(plan_ready: PlanReady, url: str, reason: Reason) -> None:
    """Apply mandatory scope and normalize international names."""
    policy = AccessPolicy(
        schemes=("http", "https"),
        ports=(80, 443),
        allowed_domains=("example.org", "xn--bcher-kva.de", "slow.org"),
        blocked_domains=("bad.example.org",),
    )
    app = service(plan_ready, Boundary(body="User-agent: *\nDisallow: /private"), policy)
    assert asyncio.run(app.inspect_target(HttpUrl(url)))[0] == reason


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (RobotsState.FORBIDDEN, Reason.FORBIDDEN),
        (RobotsState.UNREACHABLE, Reason.UNREACHABLE),
        (RobotsState.LIMITED, Reason.RATE),
        ("broken", Reason.INVALID),
        ("User-agent: *\nDisallow: /", Reason.ROBOTS),
    ],
)
def test_rules(plan_ready: PlanReady, body: str, reason: Reason) -> None:
    """Fail closed on uncertain crawler permissions."""
    app = service(plan_ready, Boundary(body=body))
    assert asyncio.run(app.inspect_target(operation().url))[0] == reason


def test_selection() -> None:
    """Merge matching groups and compare escaped paths."""
    body = (
        "User-agent: *\nDisallow: /\nUser-agent: BOT\nDisallow: /a*\nUser-agent: bot\nAllow: /abc$"
    )
    assert permits(body, "Bot", "/%61bc")
    assert not permits(body, "Bot", "/abcd")
    assert permits(body, "Bot", "/b")
    assert not permits(body, "Other", "/b")


def test_lifecycle(plan_ready: PlanReady) -> None:
    """Check cancellation, cache, stream guards, counters and rebinding."""

    async def run() -> None:
        fake = Boundary()
        app = service(plan_ready, fake)
        request = operation().model_copy(update={"request_id": plan_ready.plan.request_id})
        async with app.admit(request, redirects=1) as (decision, _):
            assert decision.reason == Reason.REDIRECT
        with pytest.raises(asyncio.CancelledError):  # noqa: PT012 - exercise context cleanup
            async with app.admit(request) as (decision, stream):
                assert decision.status == Status.CONDITIONAL
                assert decision.fetch_id == request.fetch_id
                assert decision.addresses == fake.answers
                assert stream
                stream.consume(raw=1, decoded=2)
                fake.now += 3
                async with app.admit(request) as (other, _):
                    assert other.status == Status.DEFERRED
                raise asyncio.CancelledError
        assert app.limiter.active.total() == 0
        with pytest.raises(BudgetExceededError):  # noqa: PT012 - exercise context cleanup
            async with app.admit(request) as (_, stream):
                assert stream
                stream.consume(raw=101, decoded=0)
        assert fake.reads == 1
        assert app.guard.downloaded.total() == request.max_response_bytes + 2
        async with app.admit(request) as (decision, _):
            assert decision.reason == Reason.RATE
        fake.now += 3
        fake.answers += ("10.0.0.1",)
        async with app.admit(request) as (decision, _):
            assert decision.reason == Reason.NETWORK
        fake.answers = ()
        async with app.admit(request) as (decision, _):
            assert decision.reason == Reason.DNS
        fake.answers = ("8.8.8.8",)
        async with app.admit(request, retries=2) as (decision, _):
            assert decision.reason == Reason.BUDGET

    asyncio.run(run())


def test_source_limits() -> None:
    """Bound source requests and incremental decoded and wire counts."""
    request = operation()
    limit = SourceScrapingLimits(source_id=request.source_id, max_requests=1, max_download_bytes=3)
    fake = Boundary()
    guard = ResourceGuard(make_budget(per_source_limits=(limit,)), fake.clock)
    guard.check(request, 0)
    stream = guard.start(request, AccessPolicy(max_decoded=2))
    with pytest.raises(ValueError, match="negative"):
        stream.consume(raw=-1, decoded=0)
    with pytest.raises(BudgetExceededError):
        guard.check(request, 0)
    with pytest.raises(BudgetExceededError):
        stream.consume(raw=1, decoded=3)
    with pytest.raises(BudgetExceededError):
        stream.consume(raw=3, decoded=0)
    assert guard.downloaded.total() == sum((1, 3))


@pytest.mark.parametrize("pattern", ["/a*b*c$", "/a*c", "/a*bc$", "/abc"])
def test_wildcards(pattern: str) -> None:
    """Apply wildcard segments to anchored paths."""
    assert not permits("User-agent: *\nDisallow: " + pattern, "Bot", "/abc")


def test_expired(plan_ready: PlanReady) -> None:
    """Stop before lookup when mission time has elapsed."""

    async def run() -> None:
        fake = Boundary()
        app = service(plan_ready, fake)
        fake.now = make_budget().max_duration_seconds
        request = operation().model_copy(update={"request_id": plan_ready.plan.request_id})
        async with app.admit(request) as (decision, stream):
            assert decision.reason == Reason.BUDGET
            assert stream is None
            assert fake.reads == 0

    asyncio.run(run())
