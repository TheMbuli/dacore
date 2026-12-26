# Real end-to-end validation

Real-service tests are intentionally opt-in. The normal test suite never contacts Groq, Ollama,
Brave Search, or public websites.

## Prerequisites

Configure the LLM and Brave credentials in `.env`, then verify that the configured storage root is
writable. Crawl4AI remains optional and must be installed separately before enabling browser
support. Never put credentials in command output or source control.

## Bounded manual smoke tests

Planning only:

```bash
uv run agentic-scraper "Find public information about universities in Kenya, including their names, cities and official websites"
```

Discovery with a small budget:

```bash
AGENTIC_SCRAPER_DISCOVERY_MAX_ITERATIONS=2 \
AGENTIC_SCRAPER_DISCOVERY_MAX_QUERIES=1 \
AGENTIC_SCRAPER_DISCOVERY_MAX_PROVIDER_CALLS=1 \
AGENTIC_SCRAPER_DISCOVERY_MAX_CANDIDATES=3 \
AGENTIC_SCRAPER_DISCOVERY_MAX_EVALUATIONS=2 \
AGENTIC_SCRAPER_DISCOVERY_MAX_REFORMULATIONS=0 \
AGENTIC_SCRAPER_DISCOVERY_RESULTS_PER_QUERY=3 \
AGENTIC_SCRAPER_DISCOVERY_TARGET_SOURCES=2 \
uv run agentic-scraper "Find official public information about public transport in Nairobi" --discover
```

The full CLI smoke test uses the same limits. It may still consume LLM and Brave quotas and must
not be run as a scraping campaign:

```bash
AGENTIC_SCRAPER_RUN_REAL_E2E=1 \
AGENTIC_SCRAPER_DISCOVERY_MAX_ITERATIONS=2 \
AGENTIC_SCRAPER_DISCOVERY_MAX_QUERIES=1 \
AGENTIC_SCRAPER_DISCOVERY_MAX_PROVIDER_CALLS=1 \
AGENTIC_SCRAPER_DISCOVERY_MAX_CANDIDATES=3 \
AGENTIC_SCRAPER_DISCOVERY_MAX_EVALUATIONS=2 \
AGENTIC_SCRAPER_DISCOVERY_MAX_REFORMULATIONS=0 \
AGENTIC_SCRAPER_DISCOVERY_RESULTS_PER_QUERY=3 \
AGENTIC_SCRAPER_DISCOVERY_TARGET_SOURCES=2 \
uv run pytest -m real_e2e tests/e2e -q
```

## Interpretation

`429` from an external model or search provider is an infrastructure limitation, not a successful
pipeline result. Record it as blocked or failed and retry only after the provider's rate window has
reset. A successful collection must report at least one document and the returned opaque
references must be verified through the document-storage interface.

The real test does not validate extraction or dataset construction; those components are outside
the current pipeline scope. Crawl4AI validation is also separate and is skipped when the optional
package or its browser sandbox is unavailable.
