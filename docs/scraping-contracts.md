# Scraping data contracts

[Offline content processing](content-processing.md) consumes one successful FetchResult.
The optional declared_charset preserves the HTTP charset label separately from the MIME value.
For dual browser artifacts, a document referencing the initial response as raw_document must
identify the actual rendered content_reference as processed_document. A document referencing
the selected artifact directly remains valid. The processor creates no additional storage keys.

Browser results may also carry an initial_content_reference for the actual HTTP representation.
This requires a successful browser result and two distinct stored keys. The main content_reference
describes the rendered DOM. HTTP status and redirect provenance refer to the initial acquisition.
See [offline rendering](browser.md) before consuming derived artifacts.

## Responsibility and boundary

The scraping contracts define the data exchanged between source discovery, retrieval
adapters, document storage, and a future Extraction Agent. They contain no HTTP client, browser,
crawler, storage backend, content parser, LangGraph state, or model behavior.

All contracts inherit the project's immutable `ContractModel`, reject unknown fields, support JSON
serialization, and expose JSON Schema. They validate structural consistency and provenance. They do
not prove that a URL is safe, reachable, factually correct, or authorized for retrieval.

## Contracts and relationships

- `ScrapingRequest` is the global mission. It retains the collection `request_id`, selected
  `DiscoveredSource` objects, system-controlled `ScrapingBudget`, relevant `CollectionConstraints`,
  and a separate `scraping_id`. It does not duplicate `CollectionPlan` or its dataset schema.
- `ScrapingBudget` defines global hard limits. Optional `SourceScrapingLimits` can only narrow those
  limits for specific selected source identifiers. Actual consumption belongs in
  `ScrapingStatistics`, not in the configured budget.
- `FetchRequest` describes one bounded retrieval operation. Root operations have depth zero and no
  parent; navigated resources identify the parent `ScrapedDocument`.
- `FetchResult` is the technical outcome of one retrieval. It uses generic method categories and
  never exposes HTTPX, Crawl4AI, Playwright, or parser response objects.
- `DocumentReference` is an opaque, relative storage key with optional integrity metadata. It keeps
  large content out of workflow state and contains no local absolute path or temporary URL.
- `ScrapedDocument` links a successful fetch to its original stored bytes and, optionally, a
  distinct technically prepared representation. The raw reference is always retained.
- `ScrapingError` is a sanitized, stable error category. It can represent access denial, robots
  denial, security blocking, timeout, response-size rejection, unsupported content, or other
  technical failures without provider exception types.
- `ScrapingResult` contains technical fetch results, extraction-ready document references,
  statistics, sanitized aggregate errors, warnings, timestamps, and an explicit terminal outcome.

```text
DiscoveryResult.sources
          |
          v
  ScrapingRequest (request_id, scraping_id, budget)
          |
          +----> FetchRequest (fetch_id, source_id, depth, parent_document_id)
                         |
                         v
                 FetchResult (status, URLs, DocumentReference, error)
                         |
                         v
                 ScrapedDocument
                 (raw_document + optional processed_document)
                         |
                         v
                  ScrapingResult
                         |
                         v
               future Extraction Agent
```

`DiscoveredSource.source_type` and `FetchRequest.expected_document_type` are pre-fetch technical
assumptions. `ScrapedDocument.document_type` is the format identified from retrieved content. They
must remain separate because discovery metadata may be incomplete or wrong. Likewise,
`FetchRequest.expected_content_type` is only an expected media type; `FetchResult.content_type` and
`ScrapedDocument.content_type` record the observed value when it is known.

## Validation rules

All resource locations use Pydantic `HttpUrl`, accepting syntactically valid HTTP and HTTPS URLs
only. Network safety is intentionally outside these models. All event times require a timezone.
Sizes and durations are non-negative; configured limits are positive except depth and retry counts,
which may be zero. Supplied HTTP status codes are between 100 and 599.

A successful `FetchResult` requires a final URL, retrieval method, and `DocumentReference`, and its
reported size must match the stored reference. Failed, skipped, and cancelled results require a
correlated `ScrapingError` and cannot expose stored content. A network failure can omit both HTTP
status and final URL. Skipped work has no retrieval method because no adapter should have run.

Storage keys are opaque relative identifiers. Absolute paths, traversal components, URLs, query
strings, and fragments are rejected. SHA-256, SHA-384, and SHA-512 hexadecimal digests are accepted
only at their exact lengths. Both checksum fields may remain absent when integrity metadata is not
yet available. Producers remain responsible for ensuring that otherwise valid keys and sanitized
error messages contain no credentials, personal data, or signed access tokens.

Every `ScrapedDocument` resolves to a successful `FetchResult` with the same source, URLs,
retrieval timestamp, and raw `DocumentReference`. Document and fetch identifiers are unique within
a `ScrapingResult`. Scalar technical metadata uses unique names; unknown metadata remains absent,
and an unrecognized document uses `DocumentType.UNKNOWN`.

Statistics distinguish received sources, processed sources, requests, fetch outcomes, and created
documents. `ScrapingResult` reconciles its counters with retained fetch results and documents.
A successful fetch may produce zero documents when retrieved bytes are not usable for extraction,
while a single source may require multiple fetches and a fetch may produce multiple documents.

Terminal outcomes are explicit:

| Status | Required state |
| --- | --- |
| `completed` | Documents exist, every fetch succeeded, no aggregate error |
| `partial` | Documents exist and at least one fetch was not successful |
| `no_documents` | No usable document; sources were skipped, bytes were unusable, or a budget stopped work |
| `failed` | No document and at least one failed fetch or aggregate error |
| `cancelled` | At least one operation was cancelled |

The `stop_reason` must agree with the terminal status. The contract supports objective completion,
budget exhaustion, absence of fetchable sources or usable documents, critical failure, and
cancellation.

## Budget policy

`ScrapingBudget` contains session-wide page, request, duration, byte, concurrency, depth, and retry
limits. The maximum response size cannot exceed the total download allowance, and the page limit
cannot exceed the request limit. A per-source limit cannot exceed its corresponding global limit.

`CollectionConstraints.operational.max_pages` and `max_sources` are system limits inherited from
planning. `ScrapingRequest` rejects a budget or selected-source set that exceeds them. Future
schedulers may apply stricter deployment policy, but an agent-proposed value must never relax a
system limit. Runtime resource consumption is recorded separately in `ScrapingStatistics`.

## End-to-end example

The example starts with an already validated `DiscoveryResult`. It passes only selected sources and
relevant constraints into the scraping mission, then retains the exact source and fetch identifiers
through stored content and the final result:

```python
from datetime import UTC, datetime
from uuid import UUID

from agentic_scraper.models.discovery import DiscoveryResult
from agentic_scraper.models.planning import CollectionConstraints
from agentic_scraper.models.scraping import (
    ChecksumAlgorithm,
    DocumentReference,
    DocumentType,
    FetchMethod,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapedDocument,
    ScrapingBudget,
    ScrapingRequest,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
    ScrapingStopReason,
)

discovery: DiscoveryResult = validated_discovery_result
constraints: CollectionConstraints = validated_collection_constraints
now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

mission = ScrapingRequest(
    request_id=discovery.request_id,
    scraping_id=UUID("22345678-1234-5678-1234-567812345678"),
    sources=discovery.sources,
    budget=ScrapingBudget(
        max_pages=20,
        max_requests=30,
        max_duration_seconds=300,
        max_total_download_bytes=50_000_000,
        max_response_bytes=5_000_000,
        max_concurrent_requests=4,
        max_depth=1,
        max_retries=2,
    ),
    constraints=constraints,
    created_at=now,
)

source = mission.sources[0]
fetch_request = FetchRequest(
    request_id=mission.request_id,
    source_id=source.source_id,
    url=source.canonical_url or source.url,
    expected_content_type="text/html",
    expected_document_type=source.source_type,
    timeout_seconds=20,
    max_response_bytes=mission.budget.max_response_bytes,
)
raw = DocumentReference(
    storage_key=f"raw/{mission.scraping_id}/{fetch_request.fetch_id}.html",
    size_bytes=12_345,
    content_type="text/html",
    checksum="a" * 64,
    checksum_algorithm=ChecksumAlgorithm.SHA256,
)
fetch_result = FetchResult(
    fetch_id=fetch_request.fetch_id,
    source_id=source.source_id,
    original_url=fetch_request.url,
    final_url=fetch_request.url,
    status=FetchStatus.SUCCEEDED,
    http_status=200,
    content_type="text/html",
    size_bytes=raw.size_bytes,
    duration_ms=240,
    fetch_method=FetchMethod.HTTP,
    retrieved_at=now,
    content_reference=raw,
)
document = ScrapedDocument(
    source_id=source.source_id,
    fetch_id=fetch_result.fetch_id,
    original_url=fetch_result.original_url,
    final_url=fetch_result.final_url,
    content_type=fetch_result.content_type,
    document_type=DocumentType.HTML,
    retrieved_at=fetch_result.retrieved_at,
    raw_document=raw,
)
result = ScrapingResult(
    request_id=mission.request_id,
    scraping_id=mission.scraping_id,
    status=ScrapingStatus.COMPLETED,
    fetch_results=(fetch_result,),
    documents=(document,),
    statistics=ScrapingStatistics(
        sources_received=len(mission.sources),
        sources_processed=1,
        requests_attempted=1,
        successful_fetches=1,
        failed_fetches=0,
        skipped_sources=0,
        documents_created=1,
        total_download_bytes=raw.size_bytes,
        duration_ms=240,
    ),
    stop_reason=ScrapingStopReason.OBJECTIVE_REACHED,
    started_at=now,
    completed_at=now,
)
```

The names `validated_discovery_result` and `validated_collection_constraints` deliberately represent
outputs from earlier validated phases; no global fixture or hidden service is introduced by the
contracts.

## Security requirements for retrieval implementations

FetchResult.redirect_chain records the ordered destination URLs separately from the original
URL. The default empty tuple preserves compatibility. See [HTTPXFetcher](httpx-fetcher.md).

Before any retrieval adapter is implemented, it must add the controls in the project security
baseline. In particular, adapters and schedulers must:

- resolve and validate every initial URL and redirect against loopback, private, link-local,
  metadata, and other restricted networks;
- enforce access policy, robots directives, authentication boundaries, timeouts, concurrency,
  retry, response-size, total-download, and rate limits independently of untrusted content;
- validate media types and parse files with strict CPU, memory, decompression, page-count, and
  archive-expansion limits;
- quarantine or safely reject active, malformed, encrypted, or otherwise dangerous files;
- treat retrieved text as untrusted data and prevent prompt injection from modifying system
  instructions, tool permissions, budgets, or extraction policy;
- sanitize errors and storage references before placing them in contracts, logs, or workflow state.

`ScrapingErrorCode.SECURITY_BLOCKED`, `ACCESS_DENIED`, `ROBOTS_DENIED`, `RESPONSE_TOO_LARGE`, and
`INVALID_CONTENT` allow those future controls to report deterministic outcomes. The contracts do
not implement the controls themselves.

## Current limitations

- No fetcher, access policy, scheduler, storage backend, content processor, engine, Extraction
  Agent, or LangGraph integration exists in this phase.
- URL validation is syntactic only; DNS, redirect, and SSRF validation require runtime network
  policy.
- Media types and document types are observations, not factual guarantees about stored bytes.
- `ScrapingResult` preserves source identifiers but does not embed the complete `ScrapingRequest`;
  persistence layers must store both records under the same `scraping_id` when full mission replay
  is required.
- Document metadata is intentionally limited to immutable scalar values for the MVP. A concrete
  parser requirement should justify any future nested metadata contract.
