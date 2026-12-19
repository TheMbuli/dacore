# Source discovery contracts

## Responsibility

The discovery contracts define the data exchanged between future query management, search,
evaluation, discovery, and scraping components. They contain no network calls, provider SDK
types, LLM behavior, or workflow state. Search-provider restrictions belong in provider adapters.

The contracts are immutable, reject unknown fields, serialize to JSON, and expose JSON Schema.
They establish structural consistency and provenance; they do not establish that a URL is safe to
fetch or that a source is factually correct.

## Contracts and relationships

- `SearchQuery` is one provider-neutral search instruction. Its UUID is the stable correlation
  key used by normalized results.
- `SearchResult` is one provider result. Optional provider metadata remains `None` when it is not
  available; adapters must not invent descriptions or publication dates.
- `SourceAssessment` records an actual evaluation. Its absence on `DiscoveredSource` means that
  no assessment has been performed.
- `DiscoveredSource` is a selected collection target. `discovery_queries` identifies every query
  that revealed it, while `search_result_ids` identifies the exact normalized results.
- `DiscoveryResult` contains the executed queries, normalized results, and selected sources for
  one `CollectionPlan.request_id`. It validates every provenance reference before a future
  scraping engine consumes `sources`.

```text
CollectionPlan.search_strategy
          |
          v
   SearchQuery (query_id) <----- SearchResult (query_id, result_id)
                                         |
                                         v
                                 SourceProcessor
                                         |
                                         v
                                 SourceCandidate
                                         |
          +------ DiscoveredSource <-----+
                  (discovery_queries,
                   search_result_ids)
                            |
                            v
                    DiscoveryResult
```

`planning.SourceType` describes preferred editorial categories such as government or academic
sources. `DiscoverySourceType` describes the technical format found at a selected location:
`html_page`, `api`, `pdf_document`, `csv_file`, `json_file`, `spreadsheet`, or `unknown`. They are
separate concepts and neither substitutes for the other.

## Validation rules

Queries require non-empty text and a positive result limit. Language values follow the existing
BCP 47-shaped project constraint. Domain filters accept host names without schemes or paths, must
be unique, and cannot be both preferred and excluded. No provider-specific maximum is imposed.

Result and source locations use Pydantic `HttpUrl`, which accepts only syntactically valid HTTP or
HTTPS URLs. Result ranks are positive. All discovery timestamps require a timezone. Publication,
retrieval, discovery, assessment, start, and completion times must be chronologically coherent
where their relationship is known.

Assessment scores use an inclusive **0 to 100 priority-indicator scale**:

- `relevance_score`: how well the source addresses the collection objective and schema;
- `authority_score`: strength and accountability of the source's publisher or origin;
- `freshness_score`: suitability of the source's recency for the plan's temporal needs.
- `coverage_score`: apparent ability to provide multiple records or expected fields;
- `exploitability_score`: apparent operational usefulness of the preliminary source format.

These values are ordinal priority signals, not probabilities of truth. A score of zero means the
dimension was evaluated and rated at the bottom of the scale. A criterion set to `None` means the
available metadata could not support that criterion; it is not treated as zero. At least one score
is required in a `SourceAssessment`, while `assessment=None` means the source has not been assessed
at all. `assessment_reason` is mandatory for every performed assessment, and warnings preserve
qualifications that scores cannot express. See [Source evaluation](source-evaluation.md) for the
preliminary hybrid assessment policy.

Query, result, and source UUIDs must be unique within a `DiscoveryResult`. Every result must refer
to an executed query. Every source provenance reference must resolve, and each referenced result's
query must be present in that source's `discovery_queries`. Canonical source locations are unique
within the result.

The terminal status is consistent with available data:

| Status | Required state |
| --- | --- |
| `completed` | At least one selected source and no errors |
| `partial` | At least one selected source and at least one error |
| `no_results` | At least one executed query, no selected source, and no errors |
| `failed` | No selected source and at least one error |

Normalized search results may still be present in `no_results` when candidates were returned but
none qualified as a selected source.

## End-to-end data example

Given a `CollectionPlan` whose `request_id` is retained below, a future Query Manager can turn its
`SearchStrategy` into a query. A provider adapter normalizes a result, and the Discovery Agent
selects and assesses the source:

```python
from datetime import UTC, datetime
from uuid import UUID

from agentic_scraper.models.discovery import (
    DiscoveredSource,
    DiscoveryResult,
    DiscoverySourceType,
    DiscoveryStatus,
    SearchQuery,
    SearchResult,
    SourceAssessment,
)

request_id = UUID("12345678-1234-5678-1234-567812345678")
query = SearchQuery(
    query="Lubumbashi public transport operators",
    language="en",
    geographic_scope=("Lubumbashi",),
    preferred_domains=("gouv.cd",),
    max_results=20,
)
result = SearchResult(
    query_id=query.query_id,
    title="Licensed transport operators",
    url="https://transport.example.org/operators",
    rank=1,
    provider="search-provider",
    retrieved_at=datetime(2026, 1, 1, 10, 1, tzinfo=UTC),
)
source = DiscoveredSource(
    url=result.url,
    title=result.title,
    source_type=DiscoverySourceType.HTML_PAGE,
    discovery_queries=(query.query_id,),
    search_result_ids=(result.result_id,),
    assessment=SourceAssessment(
        relevance_score=95,
        authority_score=80,
        freshness_score=70,
        assessment_reason="The page directly lists licensed operators.",
        assessed_at=datetime(2026, 1, 1, 10, 3, tzinfo=UTC),
    ),
    discovered_at=datetime(2026, 1, 1, 10, 2, tzinfo=UTC),
)
discovery = DiscoveryResult(
    request_id=request_id,
    sources=(source,),
    executed_queries=(query,),
    search_results=(result,),
    status=DiscoveryStatus.COMPLETED,
    started_at=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
    completed_at=datetime(2026, 1, 1, 10, 5, tzinfo=UTC),
)
```

The future Scraping Engine can iterate over `discovery.sources`, use `source_type` for parser
selection, and trace each target back to its query and provider result without importing provider
models.

Future search integrations must implement the provider-neutral
[Search provider port](search-providers.md). This keeps discovery logic independent from provider
SDKs and gives successful empty searches semantics distinct from technical failures.
Before evaluation, [Source processing](source-processing.md) validates, normalizes, filters, and
deduplicates provider results while retaining every admissible provenance occurrence.

## Network security boundary

`HttpUrl` performs syntax and scheme validation only. It is **not an SSRF defense** and does not
make a destination trusted. Before any future component fetches a result or source, it must apply
the controls in [the security baseline](security.md): validate DNS resolution and every redirect,
block loopback, link-local, private, metadata, and other restricted destinations, and enforce
timeouts, response-size limits, concurrency limits, content-type checks, and rate limits.
