# Agentic Scraper

Agentic Scraper is the Python engine for turning natural-language requests into traceable
datasets. Its Planning Agent converts a request into a validated collection plan or an explicit
clarification request. Its bounded Discovery Agent searches and ranks source metadata without
downloading or scraping discovered pages.

## Goals

- Plan and orchestrate future data-discovery and extraction workflows.
- Keep domain contracts independent from external service adapters.
- Validate, clean, trace, and eventually export collected data.
- Normalize, filter, and deduplicate search results before source evaluation.
- Remain reproducible, testable offline, secure by default, and straightforward to extend.

## Technology

Python 3.12, uv, LangGraph, Pydantic, Pydantic Settings, HTTPX, Ruff, Mypy, Pytest,
Coverage.py, pre-commit, and GitHub Actions.

HTTPX implements the Ollama, Groq, and Brave Search HTTP adapters. Pydantic JSON Schema constrains
model output, and Pydantic validates external responses before they can enter application state.

The optional [Crawl4AI browser adapter](docs/browser.md) renders approved HTML in a
fresh offline sandbox. Browser support is disabled by default.

## Installation

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv python install 3.12
uv sync --locked
cp .env.example .env
```

`uv sync --locked` creates `.venv` and fails if `pyproject.toml` and `uv.lock` disagree.

## Usage

Start Ollama and install a model compatible with structured output, then configure `.env`. The
defaults target `http://localhost:11434` and `qwen3:8b`.

```bash
uv run agentic-scraper \
  "Create a dataset of technology startups in Central Africa, including names, countries, industries, websites, and founding years." \
  --language en \
  --constraint "Include currently operating companies only"
# Equivalent:
uv run python -m agentic_scraper "Find public transport data for Lubumbashi"
```

For an ambiguous request:

```bash
uv run agentic-scraper "Create a dataset of local suppliers"
```

By default, the command remains non-interactive and prints a discriminated JSON result with
`status` equal to `plan_ready` or `clarification_required`. To answer clarification questions and
resume the same checkpointed session:

```bash
uv run agentic-scraper \
  "Create a dataset of African technology startups" \
  --interactive
```

Enter `/cancel` at any question to terminate explicitly. Ollama runs locally by default; standard
tests never contact Ollama, Brave Search, or another external service.

To use GroqCloud's free plan instead of local Ollama, create an API key in the Groq console and
configure `.env`:

```dotenv
AGENTIC_SCRAPER_LLM_PROVIDER=groq
AGENTIC_SCRAPER_LLM_MODEL=openai/gpt-oss-20b
AGENTIC_SCRAPER_LLM_API_KEY=gsk_replace_me
```

The Groq adapter uses the fixed HTTPS Chat Completions endpoint and best-effort JSON Schema mode;
application Pydantic validation and bounded retries remain authoritative. Available models and
free-plan limits can change, so consult the
[Groq structured-output models](https://console.groq.com/docs/structured-outputs) and
[rate-limit table](https://console.groq.com/docs/rate-limits) when changing the model.

Planning is the default and can be made explicit with `--plan-only`. To launch source discovery
after planning, configure the Brave key and run:

```bash
uv run agentic-scraper \
  "Create a dataset of public transport operators in Lubumbashi" \
  --interactive \
  --discover
```

Progress is written to stderr and validated `DiscoveryResult` JSON to stdout.

The collection graph can also pass selected sources to the scraping engine:

```bash
uv run agentic-scraper "Create a dataset of public transport operators in Lubumbashi" \
  --interactive --collect
```

`--collect` constructs the production `ScrapingRunner` automatically from the typed
configuration. Tests and programmatic callers may still inject a deterministic runner. Its
output is a validated `ScrapingResult` containing opaque document references, statistics, and
structured errors.

Collection runs launched through the installed CLI also persist lifecycle metadata in
`data/sessions.sqlite3`. Inspect them without initializing external services:

```bash
uv run agentic-scraper sessions list
uv run agentic-scraper sessions show <session_id>
uv run agentic-scraper sessions status <session_id>
```

See [Collection Session Management](docs/collection-sessions.md) for lifecycle transitions,
SQLite configuration, optimistic concurrency, and current resume limitations.

The future Extraction Agent boundary is defined by the [Extraction Data Contracts](docs/extraction-contracts.md).
These contracts reuse the Planning Agent's `DatasetSchema` and the Scraping Engine's opaque
`DocumentReference`; they do not perform extraction or proof verification themselves.

The [Fetcher port](docs/fetcher.md) defines bounded retrieval and offline test substitution.
[HTTPXFetcher](docs/httpx-fetcher.md) retrieves individual approved resources into private files.

## Configuration

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `AGENTIC_SCRAPER_LLM_PROVIDER` | Provider selector: `ollama` or `groq` | `ollama` |
| `AGENTIC_SCRAPER_LLM_MODEL` | Provider model ID | `qwen3:8b` |
| `AGENTIC_SCRAPER_LLM_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `AGENTIC_SCRAPER_LLM_TIMEOUT_SECONDS` | Per-generation timeout | `60` |
| `AGENTIC_SCRAPER_LLM_MAX_OUTPUT_TOKENS` | Maximum generated tokens per Groq call | `8192` |
| `AGENTIC_SCRAPER_LLM_MAX_VALIDATION_ATTEMPTS` | Total structured-output attempts, from 1 to 5 | `2` |
| `AGENTIC_SCRAPER_PLANNING_MAX_CLARIFICATION_CYCLES` | Human clarification cycles, from 1 to 10 | `3` |
| `AGENTIC_SCRAPER_LLM_API_KEY` | Required Groq key or optional authenticated Ollama secret | unset |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY` | Optional Brave Search subscription token | unset |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_TIMEOUT_SECONDS` | Per-request Brave timeout | `10` |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES` | Additional transient Brave attempts, from 0 to 5 | `2` |
| `AGENTIC_SCRAPER_SESSION_DATABASE_PATH` | SQLite collection-session database | `data/sessions.sqlite3` |
| `AGENTIC_SCRAPER_SESSION_PAGE_SIZE` | Default bounded session page size | `50` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_ITERATIONS` | Maximum discovery loop iterations | `5` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_QUERIES` | Maximum logical queries | `10` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_PROVIDER_CALLS` | Maximum search-adapter invocations | `10` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_CANDIDATES` | Maximum unique candidates retained | `100` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_EVALUATIONS` | Maximum candidate evaluations | `100` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_REFORMULATIONS` | Maximum strategy adaptations | `2` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_DURATION_SECONDS` | Monotonic wall-time budget | `300` |
| `AGENTIC_SCRAPER_DISCOVERY_MAX_STAGNANT_ITERATIONS` | Iterations without a new source | `2` |
| `AGENTIC_SCRAPER_DISCOVERY_RESULTS_PER_QUERY` | Requested results per query | `10` |
| `AGENTIC_SCRAPER_DISCOVERY_TARGET_SOURCES` | Unique-source discovery objective | `10` |

Secrets are represented with `SecretStr`, excluded from logs, and must remain outside version
control.

## Development commands

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run coverage run -m pytest
uv run coverage report
uv run pre-commit run --all-files
```

To apply safe formatting and lint fixes locally:

```bash
uv run ruff format .
uv run ruff check --fix .
```

## Offline content preparation

The [Content Processing Engine](docs/content-processing.md) takes a validated fetch and prepares
HTML evidence, native JSON or positioned text paragraphs for later extraction. It operates on local
artifacts or verified bytes and can be called independently of the workflows.

## Architecture

[Document Storage](docs/document-storage.md) promotes private fetcher artifacts into
immutable, run-scoped evidence. Prepare the returned request and pass opaque references
to downstream consumers. Keep the storage directory private and separate from staging.

```text
src/agentic_scraper/
├── agents/         # Planning/reformulation behavior and version-controlled prompts
├── core/           # Typed configuration and cross-cutting logging
├── infrastructure/ # Ollama, Groq, and Brave Search HTTP adapters
├── interfaces/     # Provider-neutral model and search ports
├── models/         # Immutable validated input/output contracts
├── services/       # Query, registry, processing, and evaluation behavior
├── workflows/      # LangGraph state, deterministic nodes, and routing
└── __main__.py     # Thin terminal adapter and composition root
tests/
├── unit/       # Pure, deterministic component tests
└── integration/# In-process graph and CLI boundary tests
```

Dependencies point inward: planning contracts have no provider or LangGraph dependency; the agent
depends on a `StructuredOutputModel` protocol; Ollama and Groq implement that port; and the CLI
composes the concrete objects. LangGraph owns orchestration but not schema validation decisions or
provider I/O.

The planning flow uses native LangGraph interrupts and checkpointing:

```text
START -> normalize_request -> planning_agent -> validate_planning_result
                                                |-> plan_ready -> Discovery subgraph -> END
                                                |-> clarification limit -> END
                                                `-> clarification_required
                                                          |
                                                   human interrupt
                                                          |
                                                   answer -> planning_agent
                                                   cancel -> END
```

`PlanningSessionManager` assigns a unique `thread_id`, and `InMemorySaver` isolates checkpoints by
session. `request_id` and `clarification_id` prevent cross-session and stale responses. Checkpoints
exist only for the lifetime of the current process; restarting the CLI loses suspended sessions.
See [Planning Agent design](docs/planning.md) for the complete lifecycle and error policy. The
Discovery design and contracts are documented in the [Discovery Agent](docs/discovery.md). Brave
Search implements the [Search provider port](docs/search-providers.md). The deterministic
[Source processing service](docs/source-processing.md) prepares results, and the provider-independent
[Source Evaluator](docs/source-evaluation.md) combines metadata rules with bounded semantic
assessment. Discovery composes these components but deliberately does not scrape or extract data.
The provider-independent [Scraping data contracts](docs/scraping-contracts.md) define the
boundary from selected sources through retrieval results and stored document references. The
[Scraping Engine](docs/scraping_engine.md) is integrated as the final collection node; an
Extraction Agent remains a future downstream component.

Configuration is immutable and loaded through `get_settings()`. Tests may instantiate `Settings`
directly. Logging uses the standard library and intentionally does not serialize configuration.
See [the security baseline](docs/security.md) before adding Internet access or model tools.

## Continuous integration

GitHub Actions installs Python through uv, synchronizes the locked environment, checks formatting,
linting and strict types, and enforces branch coverage. Unit and integration tests are offline and
deterministic.
