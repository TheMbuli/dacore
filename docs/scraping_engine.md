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

## Current limitations and next integration step

Browser adapters that perform additional page requests must continue to share the same
access service and resource guard. The current Crawl4AI adapter renders an offline snapshot;
it is not a recursive crawler. LangGraph integration should call `run` from a graph node,
persist the returned immutable result, and use a stable session `thread_id`; graph state
should contain the result and references rather than mutable engine instances.
