# Scraping Engine

`ScrapingEngine` is the provider-independent orchestration service for one bounded
scraping mission. It is intentionally independent from LangGraph and model providers.

## Workflow

For each deduplicated source, the engine creates a validated `FetchRequest`, invokes the
selected fetcher, promotes successful staging evidence to `DocumentStore`, processes the
promoted bytes offline, and commits the processing receipt. The raw artifact is committed
before processing, so a processing failure never removes acquisition evidence.

The default `HttpFirstSelection` uses HTTP for every source and allows browser retrieval
only for an explicit source-id allow-list. Optional fallback is restricted to successful
HTML responses whose bounded body matches a deterministic application-shell probe. It does
not fallback for access denials, CAPTCHA pages, authentication, or arbitrary HTTP errors.

## Concurrency and budgets

The engine uses a bounded `asyncio.Queue`, a fixed worker set, and per-host semaphores.
Results are sorted by priority and input order rather than completion order. Network
admission and byte/request accounting remain the responsibility of the injected fetcher
and its shared `AccessPolicyService`/`ResourceGuard`; the engine never weakens those checks.
The mission deadline cancels remaining workers and returns explicit cancelled outcomes.

## Dependency injection

```python
engine = ScrapingEngine(
    selector=HttpFirstSelection(http=http_fetcher, browser=browser_fetcher),
    store=document_store,
    staging=staging_reader,
    processor=content_processor,
)
result = await engine.run(scraping_request)
```

All boundaries are protocols or existing contracts, so tests can use deterministic fake
adapters without Internet, browsers, credentials, or an LLM. `ScrapingResult` contains
references and provenance, not document bodies.

## Production composition root

`agentic_scraper.infrastructure.scraping_composition` is the production assembly boundary.
Use `ProductionScrapingRunner` directly or the async factory:

```python
from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.scraping_composition import create_scraping_runner

async with create_scraping_runner(get_settings()) as runner:
    result = await runner.run(request)
```

Each mission receives a fresh `ResourceGuard`, `RateLimiter`, access service, HTTP fetcher,
private staging directory, processor, and engine. The `LocalDocumentStore` remains rooted at
the configured storage directory and is isolated by the request identifier. HTTP-only mode is
the default. Enabling browser support requires the provisioned offline sandbox; enabling
browser fallback without browser support is rejected during composition.

The runner uses `SystemResolver`, `SecureRobots`, `AccessPolicyService`, `PinnedTransport`,
`HTTPXFetcher`, and `LocalDocumentStore`. The browser adapter is constructed only when enabled.
Staging is removed after success, failure, or cancellation; published document bundles remain
in the configured immutable store.

## LangGraph integration

The checkpointed collection graph composes planning and discovery with an optional scraping
node:

```text
START -> planning_subgraph -> discover -> discovery_subgraph
                                      |-> no usable sources -> END
                                      `-> scraping -> END
```

`build_collection_graph` accepts the engine through the `ScrapingRunner` protocol. The node
creates a `ScrapingRequest` from the validated `PlanReady` and `DiscoveryResult`, retaining
only the immutable result, status, errors, statistics, selected sources, and document
references in checkpoint state. It never stores content bytes or adapter instances. Native
planning interrupts resume before discovery or scraping can run.

The CLI preserves `--plan-only` and `--discover`. `--collect` runs discovery and an injected
scraping engine and prints validated `ScrapingResult` JSON. The deployment composition root
must provide the engine and its mission-scoped access, fetcher, processor, staging, and
document-store dependencies.

## Current limitations and next integration step

Browser adapters that perform additional page requests must continue to share the same
access service and resource guard. The current Crawl4AI adapter renders an offline snapshot;
it is not a recursive crawler. The engine is not exactly-once across a crash after storage
publication and before checkpoint persistence; recovery should verify the run manifest and
may repeat an idempotent fetch when no completed result is checkpointed. Extraction Agent
integration remains the next workflow step.
