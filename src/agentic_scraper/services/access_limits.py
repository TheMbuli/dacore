"""Single-event-loop admission and incremental mission accounting."""

import logging
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from uuid import UUID

from agentic_scraper.models.access import AccessPolicy
from agentic_scraper.models.scraping import FetchRequest, ScrapingBudget


class BudgetExceededError(RuntimeError):
    """Stop reading immediately and discard incomplete content."""


@dataclass
class RateLimiter:
    """Share one instance per event loop across missions."""

    policy: AccessPolicy
    clock: Callable[[], float] = monotonic

    def __post_init__(self) -> None:
        """Track active calls and host deadlines."""
        self.rendering: Counter[str] = Counter()
        self.active: Counter[str] = Counter()
        self.until: dict[str, float] = {}

    def defer(self, host: str, seconds: float) -> None:
        """Extend a server-imposed cooldown."""
        self.until[host] = max(self.until.get(host, 0), self.clock() + seconds)

    @contextmanager
    def slot(self, host: str, maximum: int) -> Iterator[float | None]:
        """Reserve without waiting or yield the delay until a fresh evaluation."""
        delay = self.until.get(host, 0) - self.clock()
        if (
            delay > 0
            or self.active.total() >= min(maximum, self.policy.concurrency)
            or self.active[host] >= self.policy.per_host
        ):
            yield max(delay, self.policy.interval)
            return
        self.active[host] += 1
        self.defer(host, self.policy.interval)
        try:
            yield None
        finally:
            self.active[host] -= 1


class ResourceGuard:
    """Account for dispatched operations in a single mission."""

    def __init__(self, budget: ScrapingBudget, clock: Callable[[], float] = monotonic) -> None:
        """Start the monotonic mission deadline."""
        self.budget = budget
        self.clock = clock
        self.end = clock() + budget.max_duration_seconds
        self.requests: Counter[UUID] = Counter()
        self.downloaded: Counter[UUID] = Counter()
        self.pages: Counter[UUID] = Counter()

    def check(self, request: FetchRequest, retries: int, pages: int | None = None) -> None:
        """Check remaining capacity before reserving a dispatch."""
        b = self.budget
        source = request.source_id
        if (
            self.clock() >= self.end
            or retries < 0
            or retries > b.max_retries
            or request.depth > b.max_depth
            or self.requests.total() >= b.max_requests
            or self.downloaded.total() >= b.max_total_download_bytes
            or self.pages.total() >= min(b.max_pages, pages or b.max_pages)
        ):
            raise BudgetExceededError
        for limit in b.per_source_limits:
            if limit.source_id == source and (
                (limit.max_requests and self.requests[source] >= limit.max_requests)
                or (
                    limit.max_download_bytes and self.downloaded[source] >= limit.max_download_bytes
                )
                or (limit.max_pages and self.pages[source] >= limit.max_pages)
                or (limit.max_depth is not None and request.depth > limit.max_depth)
            ):
                raise BudgetExceededError

    def start(self, request: FetchRequest, policy: AccessPolicy) -> "StreamGuard":
        """Charge one attempt before handing control to the transport."""
        self.requests[request.source_id] += 1
        self.pages[request.source_id] += 1
        response = min(request.max_response_bytes, self.budget.max_response_bytes, policy.max_bytes)
        deadline = min(self.end, self.clock() + min(request.timeout_seconds, policy.timeout))
        return StreamGuard(self, request.source_id, response, policy.max_decoded, deadline)


@dataclass
class StreamGuard:
    """Charge even the offending chunk before aborting the transfer."""

    mission: ResourceGuard
    source: UUID
    max_raw: int
    max_decoded: int
    deadline: float
    raw: int = 0
    decoded: int = 0

    def consume(self, *, raw: int, decoded: int) -> None:
        """Pass incremental wire and expanded counts before accepting each chunk."""
        if min(raw, decoded) < 0:
            msg = "negative stream increment"
            raise ValueError(msg)
        mission = self.mission
        self.raw += raw
        self.decoded += decoded
        mission.downloaded[self.source] += raw
        if (
            mission.clock() >= self.deadline
            or self.raw > self.max_raw
            or self.decoded > self.max_decoded
            or mission.downloaded.total() > mission.budget.max_total_download_bytes
            or any(
                limit.source_id == self.source
                and limit.max_download_bytes is not None
                and mission.downloaded[self.source] > limit.max_download_bytes
                for limit in mission.budget.per_source_limits
            )
        ):
            logging.getLogger(__name__).warning("stream budget exhausted")
            raise BudgetExceededError
