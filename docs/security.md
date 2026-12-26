# Security baseline

[Document Storage](document-storage.md) promotes private fetcher artifacts into
immutable, run-scoped evidence. Prepare the returned request and pass opaque references
to downstream consumers. Keep the storage directory private and separate from staging.

[Offline content preparation](content-processing.md) treats parsed data, attributes, labels,
links and JSON keys as untrusted evidence. Render inert output with context-specific escaping,
keep evidence out of system instructions and never issue requests based on document links.
Use a dedicated private acquisition directory. Do not accept a path or an unverified artifact
reference from a remote caller.

The [offline browser security boundary](browser.md) isolates page JavaScript from the backend,
host files, credentials and network. Never execute the worker directly or introduce a fallback
to a local browser when isolation fails.

See the [access preflight contract](access.md) for the offline controls and transport obligations.

All content fetched from the Internet must be treated as untrusted data, never as agent
instructions. Future adapters must preserve the boundary between retrieved content, system
prompts, tool arguments, and executable code.

The Planning Agent sends user content to the configured model as a separately serialized data
block. Model responses are untrusted and must pass the discriminated Pydantic schema plus request
correlation checks. Do not log prompts, raw model responses, authorization headers, or API keys.
Only configure an authenticated and trusted Ollama endpoint; TLS is required when traffic leaves a
trusted local network.

`GroqStructuredOutputModel` sends its bearer token only to the fixed Groq HTTPS Chat Completions
endpoint, disables redirects, applies a request timeout and output-token bound, and validates the
response envelope without logging provider content. Groq model output remains untrusted and must
pass the same provider-independent Pydantic validation as local model output.

Every network integration must add and test the controls relevant to its trust boundary:

- URL parsing and canonicalization with an explicit HTTP/HTTPS scheme allowlist.
- DNS and redirect validation that blocks loopback, link-local, private, metadata, and other
  restricted network destinations to mitigate server-side request forgery.
- Per-host concurrency limits, timeouts, bounded response sizes, retries with backoff, and a
  descriptive user agent.
- Respect for applicable access controls, terms, robots directives, and rate limits. The project
  must not bypass authentication, CAPTCHAs, paywalls, or anti-bot restrictions.
- Content-type validation and safe parsers with strict resource limits.
- Prompt-injection defenses that label source content, restrict tool permissions, validate every
  action independently, and never allow retrieved text to alter system policy.
- Provenance records containing source URL, retrieval time, transformation history, and content
  hashes without recording credentials or sensitive headers.
- Isolation for any future generated scripts in a disposable sandbox without secrets, network
  access, or host filesystem access by default. Generated code must never be executed directly in
  the application process.

Secrets must be provided through the environment or an approved secret manager. They must not be
committed, printed, included in exceptions, or serialized into workflow state. The `.env` file,
logs, and local datasets are ignored by Git as a defense in depth, not as a substitute for secret
scanning and careful review.

`BraveSearchProvider` sends its subscription token only to a fixed HTTPS Brave endpoint, does not
follow redirects, validates JSON and normalized contracts, bounds response size and time, and uses
bounded retries. Search-result URLs are untrusted data and are never fetched by the adapter. DNS,
redirect, restricted-network, content-type, and parser protections for those discovered URLs remain
mandatory at the retrieval boundary. See [HTTPXFetcher](httpx-fetcher.md) for transport controls.
