# Agentic Scraper

Agentic Scraper is the Python engine for turning natural-language requests into traceable
datasets. Its first business capability is a Planning Agent that converts a request into either a
validated collection plan or an explicit clarification request. It does not yet search or scrape
websites through the CLI; the Brave Search adapter is available for future discovery composition.

## Goals

- Plan and orchestrate future data-discovery and extraction workflows.
- Keep domain contracts independent from external service adapters.
- Validate, clean, trace, and eventually export collected data.
- Normalize, filter, and deduplicate search results before source evaluation.
- Remain reproducible, testable offline, secure by default, and straightforward to extend.

## Technology

Python 3.12, uv, LangGraph, Pydantic, Pydantic Settings, HTTPX, Ruff, Mypy, Pytest,
Coverage.py, pre-commit, and GitHub Actions.

HTTPX implements the Ollama and Brave Search HTTP adapters. Pydantic JSON Schema constrains model
output, and Pydantic validates external responses before they can enter application state.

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

## Configuration

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `AGENTIC_SCRAPER_LLM_PROVIDER` | Provider selector; only `ollama` is implemented | `ollama` |
| `AGENTIC_SCRAPER_LLM_MODEL` | Ollama model name | `qwen3:8b` |
| `AGENTIC_SCRAPER_LLM_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `AGENTIC_SCRAPER_LLM_TIMEOUT_SECONDS` | Per-generation timeout | `60` |
| `AGENTIC_SCRAPER_LLM_MAX_VALIDATION_ATTEMPTS` | Total structured-output attempts, from 1 to 5 | `2` |
| `AGENTIC_SCRAPER_PLANNING_MAX_CLARIFICATION_CYCLES` | Human clarification cycles, from 1 to 10 | `3` |
| `AGENTIC_SCRAPER_LLM_API_KEY` | Optional authenticated-endpoint secret | unset |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY` | Optional Brave Search subscription token | unset |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_TIMEOUT_SECONDS` | Per-request Brave timeout | `10` |
| `AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES` | Additional transient Brave attempts, from 0 to 5 | `2` |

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

## Architecture

```text
src/agentic_scraper/
├── agents/         # Planning behavior and version-controlled prompts
├── core/           # Typed configuration and cross-cutting logging
├── infrastructure/ # Ollama and Brave Search HTTP adapters
├── interfaces/     # Provider-neutral model and search ports
├── models/         # Immutable validated input/output contracts
├── services/       # Deterministic source processing
├── workflows/      # LangGraph state, deterministic nodes, and routing
└── __main__.py     # Thin terminal adapter and composition root
tests/
├── unit/       # Pure, deterministic component tests
└── integration/# In-process graph and CLI boundary tests
```

Dependencies point inward: planning contracts have no provider or LangGraph dependency; the agent
depends on a `StructuredOutputModel` protocol; Ollama implements that port; and the CLI composes the
concrete objects. LangGraph owns orchestration but not schema validation decisions or provider I/O.

The planning flow uses native LangGraph interrupts and checkpointing:

```text
START -> normalize_request -> planning_agent -> validate_planning_result
                                                |-> plan_ready -> END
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
provider-independent contracts for the next phase are documented in
[Source discovery contracts](docs/discovery.md). Brave Search implements the
[Search provider port](docs/search-providers.md), but no Discovery Agent or scraping behavior is
implemented yet. The deterministic [Source processing service](docs/source-processing.md) prepares
search results, and the provider-independent [Source Evaluator](docs/source-evaluation.md) combines
metadata rules with bounded semantic assessment to rank every retained candidate. These components
are not yet composed into a Discovery Agent or exposed by the CLI.

Configuration is immutable and loaded through `get_settings()`. Tests may instantiate `Settings`
directly. Logging uses the standard library and intentionally does not serialize configuration.
See [the security baseline](docs/security.md) before adding Internet access or model tools.

## Continuous integration

GitHub Actions installs Python through uv, synchronizes the locked environment, checks formatting,
linting and strict types, and enforces branch coverage. Unit and integration tests are offline and
deterministic.
