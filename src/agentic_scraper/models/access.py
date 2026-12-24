"""Immutable system access settings and correlated preflight decisions."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field

from agentic_scraper.models.common import ContractModel, DomainName, PositiveInt

PositiveFiniteFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class BrowserPolicy(ContractModel):
    """Deployment-only offline rendering limits."""

    enabled: bool = False
    navigation_seconds: PositiveFiniteFloat = 4
    total_seconds: PositiveFiniteFloat = 8
    max_pages: Annotated[int, Field(ge=1, le=4)] = 1
    max_html_bytes: PositiveInt = 2_000_000
    wait_until: Literal["domcontentloaded", "load"] = "load"


class AccessPolicy(ContractModel):
    """Trusted deployment settings shared by all missions."""

    schemes: tuple[Literal["http", "https"], ...] = ("https",)
    ports: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = (443,)
    allowed_domains: tuple[DomainName, ...] = ()
    blocked_domains: tuple[DomainName, ...] = ()
    max_redirects: Annotated[int, Field(ge=0, le=10)] = 0
    connect_timeout: PositiveFiniteFloat = 3
    read_timeout: PositiveFiniteFloat = 5
    timeout: PositiveFiniteFloat = 10
    lookup_timeout: PositiveFiniteFloat = 2
    max_bytes: PositiveInt = 5_000_000
    max_decoded: PositiveInt = 10_000_000
    concurrency: PositiveInt = 4
    per_host: PositiveInt = 1
    interval: PositiveFiniteFloat = 2
    agent: Annotated[str, Field(pattern="^[a-zA-Z_-]+$")] = "DacoreBot"
    robots_ttl: Annotated[int, Field(ge=0, le=86400)] = 3600


class Status(StrEnum):
    """Preflight states."""

    CONDITIONAL = "conditional"
    DENIED = "denied"
    DEFERRED = "deferred"
    INCOMPLETE = "incomplete"


class Reason(StrEnum):
    """Safe audit labels."""

    READY = "ready"
    URL = "invalid_url"
    DOMAIN = "domain"
    NETWORK = "restricted_destination"
    DNS = "dns_error"
    TIMEOUT = "timeout"
    ROBOTS = "robots_denied"
    INVALID = "invalid_robots"
    UNREACHABLE = "unreachable"
    FORBIDDEN = "forbidden"
    RATE = "rate_limit"
    BUDGET = "budget"
    REDIRECT = "redirect"


class AccessDecision(ContractModel):
    """Preflight snapshot with opaque correlation and approved candidates."""

    request_id: UUID
    source_id: UUID
    fetch_id: UUID
    evaluated_at: AwareDatetime
    status: Status
    reason: Reason
    addresses: tuple[str, ...] = ()
    retry_after: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    pending: tuple[str, ...] = ("peer", "redirects", "stream")
