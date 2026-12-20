# Discovery Agent

## Responsibility

The Discovery Agent accepts a validated `CollectionPlan` and returns a `DiscoveryResult` containing
ranked, unique, evaluated, and traceable source locations. It searches metadata only: it never
downloads discovered pages, extracts records, or estimates that a source contains the requested
number of dataset records.

The domain contracts contain no network calls, provider SDK types, LLM behavior, or LangGraph
state. Search-provider restrictions belong in adapters, while orchestration state belongs in
`workflows.discovery`.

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
- `DiscoveryBudget` defines hard iteration, query, provider-call, candidate, evaluation,
  reformulation, duration, and stagnation limits.
- `DiscoveryStatistics` records logical consumption. `DiscoveryStopReason` explains every run
  produced by the workflow.
- `ManagedSearchQuery` adds plan/reformulation provenance without changing the provider-neutral
  `SearchQuery` contract.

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

Given a `CollectionPlan` whose `request_id` is retained below, the Query Manager turns its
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
    DiscoveryStopReason,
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
    stop_reason=DiscoveryStopReason.OBJECTIVE_REACHED,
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

## Discovery subgraph

The independently invokable async subgraph uses deterministic conditional edges:

```text
START
  -> initialize_discovery
  -> select_pending_query
  -> execute_search
  -> process_search_results
  -> evaluate_source_candidates
  -> evaluate_discovery_progress
  -> decide_next_action
       |-> continue -------> select_pending_query
       |-> reformulate ----> reformulate_queries
       |                         |-> new query -> select_pending_query
       |                         `-> no query --> build_discovery_result
       `-> terminal --------> build_discovery_result
                                   -> END
```

Search execution is sequential in the MVP. `SearchProvider` is injected; the graph has no direct
dependency on Brave. `SourceProcessor` remains responsible for URL admission, normalization,
filtering, type inference, and within-batch deduplication. `SourceEvaluator` remains responsible
for preliminary deterministic and semantic scoring. The workflow only coordinates these services.

The main workflow composes the existing planning subgraph with Discovery. A conditional edge enters
Discovery only for `PlanReady`; pending clarification, cancellation, and clarification-limit
termination retain their existing behavior.

## Query management and reformulation

`QueryManager` initializes FIFO queries from `CollectionPlan.search_strategy`, creates stable UUIDs,
tracks plan or reformulation provenance, and records parent query IDs for adapted queries.
Deduplication uses normalized exact text plus language and domain/geographic constraints. It does
not use token overlap or fuzzy matching, so semantically distinct queries remain distinct.

Reformulated proposals may supply only text, language, and rationale. The manager reapplies the
plan's geography and excluded domains. Inclusion criteria, exclusion criteria, temporal scope, and
quality requirements remain in the immutable plan and reformulator context; model output cannot
replace them.

`QueryReformulator` uses `StructuredOutputModel` and validates `QueryReformulationResult` with
Pydantic. The plan, executed queries, discovered source metadata, and coverage gaps are serialized
inside a labelled untrusted-data block. Search titles, descriptions, and URLs never enter the system
prompt. The model cannot execute HTTP, relax constraints, approve results, or control budgets.

If reformulation fails, valid pending queries continue. If none remain, the graph returns retained
sources with an explicit limitation.

## Source Registry

The in-state `SourceRegistry` keys candidates by the conservative normalized URL produced by
`SourceProcessor`. It merges new provenance occurrences, preserves original URLs and query/result
IDs, and retains existing evaluations. A source is reevaluated only when it is new or receives new
provenance. Final ranking is stable by aggregate score and canonical URL. The registry is
session-local and in memory; it does not share sources across requests.

## Decision rules and error policy

Rules are applied in this order:

1. Stop on a critical boundary error, such as authentication failure or uncorrelated provider data.
2. Return available data when any hard budget is exhausted.
3. Complete when the unique-source target is reached and at least one source is not low priority.
4. Stop after the configured number of iterations without a new unique source.
5. Continue while deterministic pending queries remain.
6. Reformulate when gaps remain and the reformulation and query budgets permit it.
7. Otherwise stop because no pending query remains.

Source count is only a discovery objective. It is never interpreted as evidence that the eventual
dataset contains `target_records` records.

Recoverable provider failures are recorded and later queries continue. Authentication failures,
provider correlation violations, and aggregate processing failures are critical. Existing sources
are never discarded after a later failure. Terminal mapping is:

- `completed`: sources exist, the route completed normally, and no error occurred;
- `partial`: sources exist but a budget or error limited discovery;
- `no_results`: searches completed without sources or errors;
- `failed`: no source exists and at least one error occurred.

## Budget accounting

`DiscoveryStatistics` separately counts logical queries and calls to `SearchProvider.search()`.
The Brave adapter performs bounded internal HTTP retries; the provider port does not expose their
exact count, so `provider_calls` counts adapter invocations rather than underlying HTTP attempts.
This is an explicit MVP limitation. Candidate and evaluation limits are enforced before work is
scheduled, duration uses a monotonic clock, and every loop has independent iteration, query,
provider-call, reformulation, and stagnation bounds.

## Checkpoint and replay behavior

The planning parent uses an in-memory checkpointer and stable session `thread_id`. Discovery is
compiled stateless because it contains no human interrupt and provider result models should not be
copied into the planning checkpoint namespace. The parent checkpoints the terminal result.

If the process fails while the parent Discovery node is running, retrying that node may execute a
search again. Provider calls are read-only, query IDs are stable, and normalization is idempotent,
but providers may return newer results or charge for another request. Durable production execution
should add an idempotency-aware provider-call ledger before automatically replaying that node.
`InMemorySaver` data disappears on process exit.

## CLI and multi-iteration example

Planning remains the default:

```bash
uv run agentic-scraper "Find public transport data for Lubumbashi" --plan-only
```

Run planning, optional interactive clarification, then Discovery:

```bash
uv run agentic-scraper \
  "Find public transport data for Lubumbashi" \
  --language en \
  --interactive \
  --discover
```

The CLI prints progress and the stop reason to stderr, and `DiscoveryResult` JSON to stdout. Brave
requires `AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY`; standard tests inject fakes.

For an initial query returning no source, the engine can identify the source-target deficit and ask
for a complementary French official-catalogue query. The manager reapplies geography and excluded
domains, processing admits a CSV URL, evaluation ranks it, and the registry records the adapted
query and exact result ID. With a target of one, the run ends as `completed` with
`stop_reason="objective_reached"` and `statistics.reformulations=1`.

## Limitations

- Search is sequential and the registry is in memory.
- Diversity currently uses technical format; geographic/editorial coverage remains metadata-limited.
- Search snippets support only preliminary evaluation and may be misleading.
- The graph does not download, verify, scrape, or extract source content.
- Exact underlying HTTP retry counts are unavailable through the current provider port.

## Network security boundary

`HttpUrl` performs syntax and scheme validation only. It is **not an SSRF defense** and does not
make a destination trusted. Before any future component fetches a result or source, it must apply
the controls in [the security baseline](security.md): validate DNS resolution and every redirect,
block loopback, link-local, private, metadata, and other restricted destinations, and enforce
timeouts, response-size limits, concurrency limits, content-type checks, and rate limits.
