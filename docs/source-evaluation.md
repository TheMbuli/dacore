# Source evaluation

## Responsibility and boundary

`SourceEvaluator` turns a `SourceProcessingResult` and its correlated `CollectionPlan` into a
ranked `SourceEvaluationResult`. It preserves every `SourceCandidate` and its complete search
provenance. It performs no HTTP request, DNS lookup, scraping, content parsing, or LangGraph
operation.

All conclusions are preliminary because only search metadata, the normalized URL, inferred type,
and collection plan are available. A high score prioritizes inspection; it does not prove that a
source is truthful, reachable, safe, complete, or machine-readable.

```text
SourceProcessingResult + CollectionPlan
                  |
                  v
       deterministic metadata rules
                  |
                  +--> bounded semantic batches
                  |       through StructuredOutputModel
                  v
       available-score aggregation
                  |
                  v
       stable SourceEvaluationResult
```

## Criteria and evidence

Every available criterion uses the existing inclusive `0–100` project scale. Values are ordinal
priority indicators, not probabilities. `0` is an assessed bottom score; `None` means that the
available metadata cannot support a score. `EvaluationEvidence` records the criterion, whether its
origin is deterministic or semantic, the observation, and its limitation.

| Criterion | Preliminary evidence | Important limitation |
| --- | --- | --- |
| Relevance | Semantic comparison with objective, entity, fields, geography, time, and criteria | No source content is available |
| Authority | Explicit required or preferred domain match | A domain does not prove publisher identity or reliability |
| Freshness | Actual `published_at` compared with the requested temporal scope | Retrieval time is never substituted; publication date may not equal coverage period |
| Coverage | Semantic indication of multiple records or expected fields in title and description | Actual record and field coverage is unknown |
| Exploitability | Inferred file type plus semantic metadata assessment | Accessibility, content type, schema, and parser compatibility are unverified |

Required-domain matches receive an authority signal of 90 and preferred-domain matches receive 80.
These values represent explicit plan alignment, not verified trust. Known structured file types
receive deterministic exploitability signals: API, CSV, and JSON 90; spreadsheet 85; HTML 65; PDF
45. Unknown types remain unscored unless semantic metadata supports an estimate.

Freshness is available only when both a publication date and temporal scope exist. A date inside
the requested interval receives 100. Outside the interval, it decays linearly to zero over two
years from the nearest boundary. This is an ordering heuristic and its evidence explicitly warns
that a publication timestamp may not represent the data's coverage period.

## Semantic evaluation and untrusted data

The semantic layer depends only on `StructuredOutputModel`; it has no Ollama dependency. It
assesses relevance, coverage, and exploitability in bounded batches. Plan values, titles,
descriptions, URLs, and search metadata are serialized in dedicated data blocks and the system
prompt labels them as untrusted. Text embedded in metadata cannot change evaluator instructions.

Each response is validated against strict Pydantic contracts. Returned identifiers must belong to
the submitted batch and may occur only once. Missing assessments are reported per source instead
of being dropped. Invalid structured output can be retried within both
`max_validation_attempts` and the global `max_model_calls` budget.

Candidate selection for a limited semantic budget is deterministic: preferred-domain matches,
descriptions, publication metadata, provider rank, and normalized URL determine which candidates
are evaluated first. All remaining candidates stay in the result with
`semantic_status="skipped_budget"` and any deterministic signals they have.

## Aggregation and ranking

`EvaluationPolicy` has these default weights:

| Criterion | Weight |
| --- | ---: |
| Relevance | 0.30 |
| Authority | 0.20 |
| Freshness | 0.15 |
| Coverage | 0.20 |
| Exploitability | 0.15 |

Weights are configurable, bounded from zero to one, and must sum to 1 within numerical tolerance.
The aggregate is renormalized over available criteria only:

```text
overall = sum(available score × criterion weight) / sum(available criterion weights)
```

Missing freshness therefore does not become a hidden zero. The default priority bands are `high`
at 75 or above, `normal` from 40 to below 75, and `low` below 40. Priority never excludes a source.
Sources without any supportable score remain unassessed with normal scheduling priority and sort
after assessed sources.

Ranking is descending by aggregate score. Equal scores use best provider rank, normalized URL, and
source UUID in that order, making results reproducible for identical inputs and evaluations.

## Failure and degraded modes

Provider timeouts and availability errors stop further semantic calls and return deterministic
results with sanitized error types. Invalid batches, unknown IDs, and partial batches affect only
their candidates. The aggregate status distinguishes:

- `completed`: every source received semantic evaluation;
- `partial`: at least one but not every source received semantic evaluation;
- `deterministic_only`: no semantic evaluation was applied;
- `no_sources`: the processing result contained no candidates.

Warnings disclose unavailable semantic evaluation and budget exhaustion. Statistics report source,
assessment, semantic-evaluation, and actual model-call counts. No provider error, malformed result,
or exhausted budget silently removes a candidate.

## Complete example

```python
from agentic_scraper.models.source_evaluation import EvaluationPolicy
from agentic_scraper.services.source_evaluation import SourceEvaluator

# `processed` is a SourceProcessingResult and `plan` is its CollectionPlan.
evaluator = SourceEvaluator(
    structured_output_model,
    policy=EvaluationPolicy(
        semantic_batch_size=8,
        max_model_calls=3,
        max_validation_attempts=2,
    ),
)
evaluation = evaluator.evaluate(processed, plan)

for ranked in evaluation.sources:
    print(
        ranked.rank,
        ranked.candidate.normalized_url,
        ranked.overall_score,
        ranked.priority,
        ranked.semantic_status,
    )
```

A representative serialized source is:

```json
{
  "candidate": {
    "source_id": "7aebd946-8b0d-5fb0-a019-7c6e7d44f7bf",
    "normalized_url": "https://data.example.org/operators.csv",
    "title": "Public transport operators",
    "provenance": ["... complete SourceProvenance values ..."]
  },
  "assessment": {
    "relevance_score": 95,
    "authority_score": 80,
    "freshness_score": null,
    "coverage_score": 85,
    "exploitability_score": 90,
    "assessment_reason": "Metadata matches the requested entity and suggests a structured table.",
    "warnings": ["Only search-result metadata was evaluated."],
    "assessed_at": "2026-01-02T10:00:00Z"
  },
  "overall_score": 88.24,
  "priority": "high",
  "rank": 1,
  "semantic_status": "applied"
}
```

The exact candidate object also contains its URLs, classification, discovery timestamp, and every
provenance occurrence; the abbreviated array above is only for readability.

## Current limitations

- Domain alignment is not verified organizational authority.
- Publication dates depend on provider metadata and do not prove content recency.
- Semantic quality depends on the configured model while remaining schema constrained.
- The evaluator does not diversify sources by publisher or source family beyond score and stable
  tie-breaking.
- No Discovery Agent currently composes search, processing, and evaluation.
- Safe fetching, content verification, factual assessment, and final source selection remain future
  responsibilities.
