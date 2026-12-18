# Agentic Scraper

Agentic Scraper is the Python engine foundation for turning natural-language requests into
traceable datasets. This initial phase establishes the package, quality controls, typed
configuration, and a deterministic LangGraph proof of concept. It does not yet connect to an LLM,
search engine, or website.

## Goals

- Plan and orchestrate future data-discovery and extraction workflows.
- Keep domain contracts independent from external service adapters.
- Validate, clean, trace, and eventually export collected data.
- Remain reproducible, testable offline, secure by default, and straightforward to extend.

## Technology

Python 3.12, uv, LangGraph, Pydantic, Pydantic Settings, HTTPX, Ruff, Mypy, Pytest,
Coverage.py, pre-commit, and GitHub Actions.

HTTPX is installed as the selected HTTP boundary for the next adapter, but this phase deliberately
performs no network requests.

## Installation

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv python install 3.12
uv sync --locked
cp .env.example .env
```

`uv sync --locked` creates `.venv` and fails if `pyproject.toml` and `uv.lock` disagree.

## Usage

```bash
uv run agentic-scraper "Find public transport data for Lubumbashi"
# Equivalent:
uv run python -m agentic_scraper "Find public transport data for Lubumbashi"
```

The command validates the request, runs the local LangGraph normalization node, and prints a JSON
result. It requires no credentials or network access.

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
├── core/       # Typed configuration and cross-cutting logging
├── models/     # Immutable validated input/output contracts
├── workflows/  # LangGraph state, nodes, and graph composition
└── __main__.py # Thin terminal adapter
tests/
├── unit/       # Pure, deterministic component tests
└── integration/# In-process graph and CLI boundary tests
```

Dependencies point inward: the CLI depends on models and workflows; workflows depend on models;
models do not depend on orchestration or infrastructure. Directories for agents, tools, external
interfaces, and infrastructure will be introduced only with their first concrete implementation.
This keeps the foundation aligned with clean/hexagonal architecture without speculative layers.

Configuration is immutable and loaded through `get_settings()`. Tests may instantiate `Settings`
directly. Logging uses the standard library and intentionally does not serialize configuration.
See [the security baseline](docs/security.md) before adding Internet access or model tools.

## Continuous integration

GitHub Actions installs Python through uv, synchronizes the locked environment, checks formatting,
linting and strict types, and enforces branch coverage. Unit and integration tests are offline and
deterministic.
