# HTTPX retrieval

The caller supplies a validated plan, a trusted mission budget, a shared limiter and
an existing private, writable directory. Use one service per mission and one limiter
per event loop across missions. Keep original, final and redirect URLs in protected
provenance only. Reject credentials and sensitive signed URLs at ingestion before URL
normalization. Avoid printing the full result.

```python
from pathlib import Path

from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.http_dispatch import Dispatch, SecureRobots
from agentic_scraper.infrastructure.httpx_fetcher import HTTPXFetcher
from agentic_scraper.infrastructure.pinned import SystemResolver
from agentic_scraper.services.access import AccessPolicyService
from agentic_scraper.services.access_limits import RateLimiter, ResourceGuard

limiter = RateLimiter(get_settings().access)
service = AccessPolicyService(
    plan, ResourceGuard(budget), limiter, SystemResolver(), SecureRobots()
)
fetcher = HTTPXFetcher(Dispatch(service), Path("private-downloads"))
result = await fetcher.fetch(request)
if result.content_reference:
    saved = Path("private-downloads") / result.content_reference.storage_key
```

## Trust boundary

Each GET requires a live conditional admission. The DNS provider resolves an absolute
name. All answers must pass the destination classifier. The first candidate is dialed
numerically by the HTTPcore network backend. Verify the peer address and port before
returning the socket to HTTPcore for TLS or HTTP. Preserve logical authority for Host,
certificate verification and SNI. The raw HTTPX path and query must match the admitted
target. Keep TLS verification enabled. Deploy independent egress controls against
privately routed public addresses and service-specific destinations.

Dispatch owns an AsyncClient and a single HTTP/1.1 connection per hop. Context exit
closes the response and pool. Zero idle connections deliberately trades handshake time
for isolation across DNS changes, TLS names and cookies. Environment proxies, HTTP/2,
automatic redirects and pool retries are disabled. Injected transports and providers
are trusted test boundaries capable of replacing network enforcement. Dispatch raises
verbose HTTPX and HTTPcore logger thresholds to WARNING process-wide. Avoid enabling
wire traces because they can expose URLs and headers.

SecureRobots uses task-local provenance and the same restricted transport for the
fixed /robots.txt endpoint. It charges a request and page, applies the smaller byte
limit including a 512000 byte parser cap, accepts UTF-8 plain text, and rejects all
robots redirects. Only 404 and 410 imply absence. AccessPolicyService handles cache
and interpretation. Reserve capacity for this operation and the following host delay.
Rate limiting, robots state and budgets are local to the injected components.

Resolve a single Location explicitly against the current URL and preserve the ordered
targets in redirect_chain. Recheck scope, DNS, robots and capacity on each hop. Reject
loops, credentials, scheme or port changes. Treat untrusted URL metadata as sensitive.
The client sends no application credentials. Respect all access restrictions.

## Operations and limits

AGENTIC_SCRAPER_ACCESS__CONNECT_TIMEOUT defaults to 3 seconds and READ_TIMEOUT to 5
seconds of inactivity. The outer deadline is the earliest of the mission deadline,
request timeout and deployment timeout (10 seconds). It includes DNS, robots, host
waits, retries and redirects. Defaults are HTTPS on 443, DacoreBot, zero redirects,
4 concurrent calls and 1 per host with a 2 second interval. See [access](access.md).
ScrapingBudget.max_retries defaults to zero. Eligible GET failures include temporary
network errors, timeouts and HTTP 408, 429, 502, 503 and 504. Exponential delay uses
the system interval as its base. Retry-After dates or seconds extend the host cooldown.
If the wait exceeds the available budget, return the original failure. Every new
dispatch must acquire another permit. Refusals and authentication challenges stop.

Accept only 200 responses with declared HTML, XHTML, JSON, plain text, CSV, PDF or
octet-stream media types. Declared MIME is unverified. Quarantine all bytes. Reject
compressed encodings, empty bodies, contradictory sizes and partial responses.
Identity coding makes raw payload bytes and decoded bytes equal. Increment the guard
before each write. The tightest applicable response, expanded, source or mission
limit wins. Counters cover payload chunks delivered to the reader, excluding protocol
overhead and discarded unread error bodies. Failed streams can exceed a threshold by
the single chunk that triggered termination. The caller owns local file retention,
permissions and cleanup. Writes are synchronous bounded local operations. Use fast
local disk since event-loop deadlines cannot interrupt a blocking filesystem call.

A successful result references a closed local file with verified size. Policy skips
and failed attempts carry sanitized ScrapingError values. Cancellation propagates
after cleanup. Logs correlate fetch and source IDs, HTTP status, final attempt size,
duration, hop count and retry count. The service separately records admission reasons.

## Evidence and residual risk

The offline suite uses scripted HTTP responses, a real HTTP/1.1 pool with mock socket
and controlled DNS changes. A separate local TCP experiment checked peer refusal
before transmission. Public TLS chains, deployment routing and external DNS behavior
require environment-specific verification. First-answer pinning can reduce availability.
Recheck the transport integration after upgrades to the locked HTTPX 0.29.0 and
HTTPcore 1.0.9 versions. No parsing, business extraction or permanent storage lifecycle
is provided by this adapter.

See HTTPX [async streaming](https://www.python-httpx.org/async/),
[custom transports](https://www.python-httpx.org/advanced/transports/),
[timeouts](https://www.python-httpx.org/advanced/timeouts/),
[pool limits](https://www.python-httpx.org/advanced/resource-limits/) and
[OWASP SSRF guidance](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html).
