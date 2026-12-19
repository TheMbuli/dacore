# Source processing

## Responsibility

`SourceProcessor` is the deterministic boundary between normalized search results and future
source evaluation. It performs no HTTP request, DNS lookup, LLM call, scraping, or LangGraph
operation. Given `SearchResult` values and their `CollectionPlan`, it returns unique admissible
`SourceCandidate` values plus explicit rejection records and validated statistics.

```text
SearchResult[] + CollectionPlan
             |
             v
 validate URL -> normalize -> filter -> group by normalized URL
                                      -> merge metadata and provenance
                                      -> infer preliminary type
             |
             v
SourceProcessingResult(candidates, rejected, statistics, warnings)
```

## Contracts

- `SourceProvenance` retains one occurrence's result ID, query ID, provider, rank, original URL,
  publication time, and retrieval time.
- `SourceTypeClassification` distinguishes an `inferred` technical type from `unknown`. This
  phase never claims that a type is confirmed.
- `SourceCandidate` contains a stable UUID, representative original URL, normalized URL, merged
  metadata, complete provenance, preference match, and earliest discovery time. It intentionally
  has no `SourceAssessment`.
- `RejectedSource` identifies the rejected result and one machine-readable reason.
- `SourceProcessingResult` validates received, retained, rejected, and merged-duplicate counts as
  well as global result-ID and normalized-URL uniqueness.

`CollectionPlan.collection_constraints.user.required_domains` and `excluded_domains` are explicit
mandatory rules. `CollectionPlan.search_strategy.preferred_domains` remains a preference: it can
prioritize a candidate when `max_sources` applies, but never excludes another domain on its own.
Natural-language inclusion and exclusion criteria are not parsed; warnings disclose that they
remain for a later evaluator.

## URL validation and normalization

Only syntactically valid HTTP and HTTPS URLs are admitted. The processor rejects missing or
single-label domains, malformed percent escapes, embedded credentials, whitespace or control
characters, non-global IP literals, and statically local names such as `localhost` and `.local`.
Unicode host names are encoded with IDNA.

Normalization is conservative and idempotent:

- scheme and host are lowercased;
- default ports 80 and 443 are removed only for their matching schemes;
- internationalized domains use their ASCII IDNA representation;
- Unicode path characters and percent escapes receive stable encoding;
- known advertising parameters such as `utm_*`, `gclid`, `fbclid`, and `msclkid` are removed;
- functional query fields retain their order and values;
- non-default ports, paths, resource IDs, pagination, fragments, and trailing slashes are retained;
- HTTP and HTTPS remain distinct, as do `www` and bare domains.

The normalized value is a local comparison key, **not** a canonical URL confirmed by the source.
The original URL received by the processor remains in every provenance entry.

## Filtering, deduplication, and merge policy

Domain matching accepts the configured domain and its subdomains, but not lookalikes. For example,
`data.example.org` matches `example.org`; `malicious-example.org` does not. Exclusions are applied
before requirements. The operational `max_sources` limit is applied after deduplication, with
preferred-domain candidates first, then best rank and normalized URL.

Deduplication uses a dictionary keyed by normalized URL and is linear in the number of results.
It works across queries and providers. Candidate UUIDs use UUIDv5 over that normalized URL, so
repeated processing is stable. Metadata conflicts use these rules:

1. title and representative URL come from the lowest rank, then provider name and result UUID;
2. description uses the longest available value, with lexical tie-breaking;
3. every unique provenance occurrence is retained in a stable order;
4. discovery time is the earliest retrieval time;
5. no missing value is fabricated.

Known file extensions infer HTML, PDF, CSV, JSON, or spreadsheet types. A path merely containing
`api` remains `unknown`; API usability and content type require later HTTP verification.

## Example

Two provider results:

```text
Brave: https://DATA.example.org/report.pdf?utm_source=search (query A, rank 2)
Exa:   https://data.example.org/report.pdf                    (query B, rank 1)
```

produce one candidate:

```text
normalized_url: https://data.example.org/report.pdf
classification: pdf_document / inferred
provenance: [query A / Brave / rank 2, query B / Exa / rank 1]
duplicate_count: 1
kept_count: 1
```

## Security boundary and limitations

Validation is static and syntactic. It does not resolve DNS and therefore cannot prevent DNS
rebinding or a public hostname resolving to a private, loopback, link-local, or metadata address.
The future Scraping Engine must validate DNS answers and every redirect immediately before each
connection. It must also enforce response limits and content-type-specific parsing.

The processor cannot recover provider text that was already normalized by `SearchResult`, confirm
canonical links, infer formats without clear extensions, or evaluate semantic free-text criteria.
The current planning contract also has no structured technical-resource-type exclusions, so none
are inferred from free text or applied at this stage.
Rejected URLs containing embedded credentials are sanitized in reports, and logs contain only
counts and rejection codes.
