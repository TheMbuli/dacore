# Retrieval admission

Untrusted discovery results, DNS answers, redirects and compressed bodies can expose
internal services, evade scope or exhaust resources. The trusted composition root passes
Settings.access to a shared RateLimiter and creates one ResourceGuard per ScrapingBudget.
Only the system sets policy. Plan exclusions add to system blocks and mandatory domain
sets intersect on label boundaries. Preferred domains affect ranking only.

```mermaid
flowchart TD
 R[FetchRequest] --> A[AccessPolicyService.admit]
 A --> U[HTTP URL and domain scope]
 U --> D[All DNS answers or literal]
 D --> B[Origin robots rules]
 B --> G[Mission and source budgets]
 G --> L[Shared rate limiter]
 L --> C[AccessDecision and optional StreamGuard]
 C -. conditional .-> T[Pinned HTTP transport]
 T -->|each redirect or retry| A
```

Use async with service.admit(request) as (decision, stream) for each dispatch.
Only conditional with a stream permits moving on to transport checks inside that context.
The permit expires on exit including exceptions and cancellation. Each decision carries
UTC time and request, source and fetch UUIDs. Keep the original request separately.
Logs report opaque fetch IDs and reason labels. counts aggregates reasons per mission.

| Status | Reason | Consumer action |
| --- | --- | --- |
| conditional | ready | Pin an approved address and enforce pending checks |
| denied | restricted_destination | Stop even if another answer is public |
| incomplete | dns_error | Stop until fresh evidence is available |
| deferred | rate_limit | Respect cooldown and reevaluate within budget |

## Deployment limits

Settings accepts AGENTIC_SCRAPER_ACCESS__ variables as shown in .env.example.
Defaults permit HTTPS on 443 with zero redirects. Empty domain lists impose no
additional scope restriction. Set an explicit deployment allowlist where possible.
Use lowercase IDNA ASCII rules. Enable HTTP and port 80 explicitly if required.
Validate raw URLs before normalization because HttpUrl can repair malformed input.
Reject ambiguous authority, control characters, credentials and bad escapes upstream.

Each lookup has two seconds. Dispatch defaults to ten seconds, 5 MB wire and 10 MB
expanded per response. Apply the earliest deadline including mission time and enforce
it around stalled reads via asyncio.timeout_at with a compatible monotonic clock.
Call stream.consume(raw=wire_delta, decoded=expanded_delta) for every chunk including
decoder flushes. Bound decoder output before allocation. Abort on BudgetExceededError,
discard partial content and keep consumed counts. Wire totals include offending bytes.
Reserve conservatively one page and request per dispatch including retries and hops.
The trusted caller maintains cumulative retries and redirects, supplies both on every
admission and enforces mission source selection. Share the limiter on one event loop.
Defaults allow four concurrent operations, one per host and two seconds between starts.
Use limiter.defer with the normalized host and the full server delay on Retry-After.
Recheck immediately before dispatch. Counters and cooldowns are process-local.

## Retrieval boundaries

Follow [OWASP SSRF prevention](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html).
Resolve all A and AAAA records on each admission. Reject mixed restricted answers.
The address classifier is conservative for IPv6 and cannot infer private routing of
public space. Enforce deployment egress restrictions and block internal service ranges.
A DNS snapshot alone leaves a rebinding window. HTTPXFetcher must connect directly
to an approved numeric address, preserve Host and TLS SNI, verify certificates and
check the connected peer before transmitting application data. Disable implicit proxies,
automatic redirects and hidden retries. Recheck pooled connections. Resolve relative
Location against the current URL and repeat admission even for same-host redirects.
Reject unsafe raw targets before parsing. Test this with controlled transport fixtures.

The injected RobotsProvider supplies bounded UTF-8 data for /robots.txt using separate
secure retrieval with only recursive robots evaluation omitted. Apply equivalent DNS,
peer, rate, budget and redirect controls. Map confirmed absence (404/410) to ABSENT,
401/403 to FORBIDDEN, 429 to LIMITED and network or server errors to UNREACHABLE.
Honor Retry-After at the provider boundary. Other uncertain responses fail closed.

The [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html) evaluator merges matching
product groups for DacoreBot, falls back to wildcard, compares path and query with
percent normalization and supports wildcard and end anchors. Longest normalized rule
wins with Allow on ties. This restrictive subset rejects malformed groups, empty files
and files exceeding 512000 bytes. Valid permitted files and confirmed absence are
cached by origin for one hour by default, at most 24 hours. Zero disables reuse.
Robots instructions grant no general permission to access or reuse data.

[HTTPXFetcher](httpx-fetcher.md) implements the system resolver, robots bootstrap,
peer check, deadlines, declared type validation and identity stream accounting.
Other transports must independently enforce these controls.
