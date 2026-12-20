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
- `UserCollectionConstraints.required_domains` and `excluded_domains` represent only explicit,
  machine-enforceable domain rules. They remain distinct from discovery preferences.
- `CollectionPlan` combines objective, schema, search strategy, constraints, assumptions, and
  quality requirements.
- `ClarificationAnswer` associates an answer with its exact question.
- `ClarificationResponse` correlates an answer or cancellation with both the dataset request and
  the currently pending clarification.
- `ClarificationExchange` is an immutable answered request/response pair retained in chronological
  history.
- `PlanningTerminated` represents cancellation or exhaustion of the clarification-cycle limit. It
  is created deterministically by the workflow, never by the LLM.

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

## Human-in-the-loop lifecycle

```text
START
  -> normalize_request
  -> planning_agent
  -> validate_planning_result
       |-> PlanReady ---------------------------------------------> END
       |-> clarification limit -> PlanningTerminated ------------> END
       `-> ClarificationRequired
             -> interrupt(response_schema=ClarificationResponse)
                   |-> cancel -> PlanningTerminated --------------> END
                   `-> answer -> append ClarificationExchange
                                  -> planning_agent
```

The graph is compiled with `InMemorySaver`. Each call to `PlanningSessionManager.start()` creates
or accepts a UUID used as LangGraph's `thread_id`. A clarification pauses inside
`human_clarification_node`; the caller resumes the same thread with
`Command(resume=ClarificationResponse)`. LangGraph restarts that node from its beginning, so all
logic before `interrupt()` is deliberately pure and idempotent.

Checkpointed state contains only:

- the immutable original `DatasetRequest`;
- its normalized prompt;
- the current planning outcome;
- ordered answered clarification exchanges;
- current and maximum clarification-cycle counts;
- the deterministic route.

The original request is never overwritten. The Planning Agent receives it plus the full structured
history on every subsequent cycle and is instructed not to repeat answered questions.

Before resuming, the session facade verifies that the thread exists and is suspended, both UUIDs
match, and every pending question has exactly one non-empty answer. Unknown sessions, completed
sessions, stale responses, partial responses, and cross-request responses fail explicitly without
consuming the interrupt.

## CLI interaction

Use interactive mode to keep the in-memory checkpoint alive while answering questions:

```bash
uv run agentic-scraper \
  "Create a dataset of African technology startups" \
  --interactive
```

The CLI displays every pending question, rejects blank answers, resumes the thread, and repeats
until it receives a plan or terminal result. Enter `/cancel`, press Ctrl-C, or send EOF to cancel.
Without `--interactive`, the CLI preserves the previous behavior and prints the first plan or
clarification as JSON.

## Checkpoint limitations

`InMemorySaver` provides isolation and resumability only inside one running process. All sessions
and checkpoints disappear when the process exits, so a non-interactive CLI invocation cannot be
resumed by a later invocation. It is not suitable for multiple application processes or durable
production recovery. A future deployment should inject a persistent LangGraph checkpointer such
as SQLite for local durability or PostgreSQL for production, without changing the domain
contracts or Planning Agent.

## Extensibility

A future provider implements `StructuredOutputModel`; it does not change contracts, the Planning
Agent, or the workflow. Durable checkpoint storage can replace `InMemorySaver` at the workflow
boundary. General conversation memory and extraction remain outside the current scope. A validated
`PlanReady` result can now enter the independently testable [Discovery Agent](discovery.md);
Discovery never runs for a pending or terminated planning result.
