# Planning Agent design

## Responsibility

The Planning Agent translates a `DatasetRequest` into a `PlanningResult`. It does not discover
sources, access the Internet, scrape content, or verify factual claims. User text is serialized in
a dedicated `<dataset_request>` data block and never interpolated into the system prompt.

`PlanningResult` is a Pydantic discriminated union:

- `PlanReady` (`status: "plan_ready"`) contains a `CollectionPlan`.
- `ClarificationRequired` (`status: "clarification_required"`) contains focused questions and the
  missing information that prevents trustworthy planning.

The model may state low-risk assumptions instead of asking unnecessary questions. Materially
ambiguous entity, geographic, temporal, or output requirements require clarification.

## Contracts

- `DatasetRequest` holds a UUID, prompt, optional BCP 47 language code, and explicit user
  constraints. The original `query` input name remains a temporary validation alias.
- `FieldDefinition` restricts logical field types to string, integer, float, boolean, date, URL,
  and list.
- `DatasetSchema` enforces unique field names and resolvable unique keys.
- `SearchStrategy` requires non-empty future discovery queries and can describe source,
  geographic, temporal, domain, and language preferences.
- `CollectionConstraints` separates user requirements from system operational limits.
- `CollectionPlan` combines objective, schema, search strategy, constraints, assumptions, and
  quality requirements.

All contracts are immutable, reject unknown fields, serialize to JSON, and expose JSON Schema.
Validation establishes structural consistency only; it does not prove that a company, date,
domain, or source exists.

## Provider boundary and error policy

`StructuredOutputModel` is the only provider-facing port. `OllamaStructuredOutputModel` is the
first adapter and calls `POST /api/chat` through HTTPX with streaming disabled, temperature zero,
and the `PlanningResult` JSON Schema supplied in `format`.

The Planning Agent retries only schema-invalid content and includes a structural correction
summary. Attempts are bounded by `AGENTIC_SCRAPER_LLM_MAX_VALIDATION_ATTEMPTS`. Timeouts,
connectivity failures, malformed provider envelopes, and rejected HTTP requests are surfaced as
explicit provider errors without automatic retry. This avoids multiplying load during outages.

The agent also rejects any response whose `request_id` differs from the input. Provider response
bodies, API keys, and prompts are not logged.

## Extensibility

A future provider implements `StructuredOutputModel`; it does not change contracts, the Planning
Agent, or the workflow. A future clarification loop can reuse the same `request_id`, append the
answers as user constraints, and invoke a graph compiled with a checkpointer. Persistence,
conversation storage, and additional agents are outside the current scope.
