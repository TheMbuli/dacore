# Fetcher port

[Document Storage](document-storage.md) promotes private fetcher artifacts into
immutable, run-scoped evidence. Prepare the returned request and pass opaque references
to downstream consumers. Keep the storage directory private and separate from staging.

[Crawl4AIFetcher](browser.md) composes the HTTP adapter with a disposable offline browser.

See the [HTTPX implementation](httpx-fetcher.md) for secure GET and local file ownership.

Inject a Fetcher into the caller by argument. Each await fetch(request) handles one
validated FetchRequest. The caller retains request_id and navigation ancestry, allocates
the remaining ScrapingBudget and accounts for actual use. Preserve fetch_id, source_id
and original_url from request.url in FetchResult. Record the actual final URL, method,
timestamp, duration, observed media type, size and HTTP status where applicable.

The adapter releases per-call resources on every exit. The composition root closes shared
clients and browsers it creates. Enforce timeout_seconds across the operation and
max_response_bytes while streaming, including decoded data. Bound retries, concurrency,
rate and aggregate consumption within the allocated limits.

Follow the [security baseline](security.md). Check authorization, robots directives and
access controls. Pydantic checks syntax only. Validate schemes and resolved addresses
at connection time for every destination, including redirects and browser subrequests.
Reject restricted destinations, bound redirect counts and verify TLS certificates and
hostnames. Treat remote bytes as untrusted data. Keep credentials, sensitive URLs,
headers and bodies out of logs, errors and workflow state.

## Outcomes

Keep raw bytes outside graph state. Return SUCCEEDED only after confirmed persistence
of usable content with a matching DocumentReference in content_reference. Discard partial
bytes on failure. An adapter without persistence must defer success until storage exists.
For every other status return a sanitized ScrapingError with both IDs and no reference.

- FAILED covers NETWORK_ERROR, TIMEOUT, HTTP_ERROR, ACCESS_DENIED, UNSUPPORTED_CONTENT,
  INVALID_CONTENT and RESPONSE_TOO_LARGE.
- SKIPPED covers preflight refusal without a retrieval method. Use SECURITY_BLOCKED for
  unsafe destinations and ROBOTS_DENIED for robots exclusions. A blocked redirect after
  retrieval starts is FAILED with SECURITY_BLOCKED.
- Malformed input raises Pydantic ValidationError before dispatch. Reject malformed
  redirect targets as SECURITY_BLOCKED.
- CANCELLED with error code CANCELLED describes an explicit operation interruption.
  Always propagate asyncio.CancelledError when the calling task is cancelled.
- Raise sanitized FetcherError for technical faults preventing a reliable result,
  including inconsistent adapter output. Report each failure once.

## Offline example

A second adapter can implement the protocol structurally using a prepared failure fixture.

```python
import asyncio

from agentic_scraper.interfaces import Fetcher
from agentic_scraper.models.scraping import FetchRequest, FetchResult
from tests.fakes import FakeFetcher
from tests.unit.test_fetcher import operation
from tests.unit.test_scraping_models import make_failed_fetch


class DisconnectedFetcher:
    async def fetch(self, request: FetchRequest) -> FetchResult:
        return make_failed_fetch(fetch_id=request.fetch_id, source_id=request.source_id)


async def check(adapter: Fetcher) -> None:
    assert await adapter.fetch(operation()) == make_failed_fetch()


fake = FakeFetcher(make_failed_fetch())
asyncio.run(check(fake))
assert fake.received_requests == (operation(),)
asyncio.run(check(DisconnectedFetcher()))
```

For success, supply documents={reference.storage_key: body} to FakeFetcher with a
matching result. The fixture map verifies presence and length only. See
[contract tests](../tests/unit/test_fetcher.py) for HTML and JSON examples.
