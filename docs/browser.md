# Offline Crawl4AI browser fetcher

Use this adapter for a public UTF-8 HTML response whose inline scripts build the DOM.
Use HTTPXFetcher alone for the original bytes. A site needing remote JavaScript, API data,
cross-origin frames, user interaction or a logged-in session is outside this profile.
The result can be incomplete even when the browser observes a normal load event.

```mermaid
flowchart TD
    F[FetchRequest] --> G[Deployment and deadline checks]
    G --> H[HTTPXFetcher]
    H --> A[Access policy, DNS, robots, quotas, redirects and pinned transport]
    A --> I[Private HTML input]
    I --> B[Disposable offline Chromium namespace]
    B --> P[Single intercepted synthetic document]
    P --> D[DOM snapshot]
    D --> V[Bounded UTF-8 validation and private file]
    V --> R[FetchResult with two references]
```

## Composition

The deployment owns settings, a shared RateLimiter, a mission ResourceGuard and a
private directory. Use the same trusted HTTP composition as in the
[HTTPX guide](httpx-fetcher.md). Only the application composition root may supply a
renderer, resolver, robots provider or transport. Keep these capabilities out of agent
inputs. The Renderer protocol allows deterministic SDK substitution in tests.

```python
from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.crawl4ai_fetcher import Crawl4AIFetcher
from agentic_scraper.models.scraping import FetchStatus

fetcher = Crawl4AIFetcher(http, get_settings().browser)
result = await fetcher.fetch(request)
if result.status == FetchStatus.SUCCEEDED:
    initial = result.initial_content_reference
    rendered = result.content_reference
```

A controlled fixture such as the following generates a DOM attribute at load.

```html
<html><body><script>document.body.id = 'ok'</script></body></html>
```

A successful browser result has fetch_method browser, original and final HTTP provenance,
and a separate UTF-8 text/html DOM file. HTTP status comes from the actual exchange.
The synthetic document's status and origin are never presented as remote observations.
The application owns both files and must treat both as hostile. Keep the initial file as
the raw_document when mapping downstream. Never serve either inline in a trusted UI.
Failed rendering removes the unpublished input. Task cancellation propagates and cleanup
releases the page slot. Logs contain identifiers, size, duration, hop count and safe codes.
URLs in result provenance can contain sensitive query parameters. Restrict access to results.

## Required deployment

The ordinary Python environment remains sufficient for HTTP. Provision a **separate**
minimal Linux root at /opt/dacore-renderer/rootfs. Build it in a disposable image builder,
with a Python 3.12 runtime, matching dynamic loader, CA certificates, fonts and browser
libraries. Inside that build environment only, copy browser-requirements.txt to /build
and run the following installation commands.

```bash
python3.12 -m venv /venv
/venv/bin/python -m pip install -r /build/browser-requirements.txt
PLAYWRIGHT_BROWSERS_PATH=/browsers /venv/bin/python -m playwright install --with-deps chromium
```

Review and lock the full dependency graph for your target platform. Ship only the
dedicated runtime filesystem, with empty /worker.py, /work, /dev and /proc mount points.
Ensure /venv/bin/python resolves inside the image. Supply no host root, source checkout,
home directory, sockets, credentials or mission files. Keep the root and its parents
administrator-owned and immutable to the application. Run the backend unprivileged with
Linux Bubblewrap at /usr/bin/bwrap supporting mandatory user, network and PID isolation,
a clean environment and sized tmpfs. Chromium's own sandbox must work under nested
namespaces. Provision a dedicated cgroup v2 with finite memory.max, pids.max and cpu.max
visible at /sys/fs/cgroup. Set actual capacity according to load tests, monitor OOM
events and enforce disk quotas for the private artifacts. The preflight tests for finite
ceilings and image layout. Administrators must verify cgroup membership, ownership, image
integrity, kernel support and limits before enabling deployment. Run the opt-in test first.

```bash
RUN_OFFLINE_BROWSER=1 uv run pytest -q tests/integration/test_browser.py -k browser_smoke
```

This test uses only a synthetic inline script and a blocked navigation. It never enables
an external origin or changes application settings. Verify TLS and peer pinning separately
at the HTTP boundary. Keep browser mode disabled if the smoke test fails.

## Controls

AGENTIC_SCRAPER_BROWSER__ENABLED defaults to false. Set it to true only after provisioning.
The remaining suffixes and defaults are listed in .env.example.

| Setting | Default | Meaning |
| --- | ---: | --- |
| NAVIGATION_SECONDS | 4 | DOMContentLoaded or load navigation deadline |
| TOTAL_SECONDS | 8 | Includes HTTP, startup, rendering and shutdown |
| MAX_PAGES | 1 | Concurrent renderers per shared limiter, hard range 1 to 4 |
| MAX_HTML_BYTES | 2000000 | Per-artifact cap on both input and output |
| WAIT_UNTIL | load | Only load and domcontentloaded are accepted |

The shortest request, mission and system deadline wins. Source, mission and deployment
network counters, host delays and robots bootstrap remain with the [HTTP adapter](access.md).
Each dispatched HTTP hop costs a request. The browser makes zero external requests by
design. Serving a buffer from memory adds zero network bytes. The renderer uses separate
page slots shared by final host and globally, bounded by host, mission and system capacity.
The most restrictive applicable byte limit controls both artifacts. Local DOM bytes do
not consume download counters. Full DOM serialization can briefly exceed the output
limit inside the sandbox, so kernel memory and process ceilings are mandatory.
Deadlines bound async waits. Synchronous local filesystem calls and cancellation cleanup
can extend elapsed time. The composition root must use a private, fast local filesystem.

One OS namespace, process tree, browser, nonpersistent context and page are allocated per
render. Bubblewrap removes host network access and capabilities and mounts only the
dedicated root, worker, isolated proc, minimal devices and a 128 MiB scratch filesystem.
A fresh offline context blocks service workers and downloads. The first main GET is
fulfilled at a synthetic origin with a restrictive CSP allowing inline scripts. Routes
abort subsequent HTTP requests and close WebSockets. Errors, popups, navigation changes,
oversize output and recognized challenge markers cause refusal. Timing-dependent or
CSP-blocked actions can be invisible to routing. Successful snapshots therefore include
an explicit completeness warning. Require deployment egress filtering as independent
defense and keep the browser patched. Browser network access stays disabled even after
activation. Enabling connected rendering would require admission for every connection,
peer validation, DNS and redirect controls, per-response streaming budgets and coverage
of non-HTTP channels enforced outside Chromium.

Crawl4AI supplies BrowserConfig, CrawlerRunConfig and CrawlResult. Playwright owns the
browser directly so interception precedes the first document and the Chromium sandbox
is explicitly required. AsyncWebCrawler would add its own navigation and processing.
The worker disables caching and uses no extraction, Markdown generation or model.
The process supervisor is killed and reaped on cancellation or output overflow.
A deployment failure never triggers a host-browser fallback.

## Verification scope

Standard tests exercise the HTTP admission boundary with offline transports, simulated
SDK events, stream limits, namespace arguments, failure cleanup, deadlines, concurrent
admission, cancellation and provenance. The optional test requires the dedicated image.
A mock result cannot verify real JS execution, kernel isolation or browser compatibility.
Validate namespace membership, denied connections, memory exhaustion and orphan process
cleanup independently in the target environment before enabling untrusted workloads.

Official references include [Crawl4AI configuration](https://docs.crawl4ai.com/api/parameters/),
[AsyncWebCrawler](https://docs.crawl4ai.com/api/async-webcrawler/),
[Playwright network handling](https://playwright.dev/python/docs/network) and
[BrowserContext](https://playwright.dev/python/docs/api/class-browsercontext).
