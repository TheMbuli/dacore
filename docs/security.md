# Security baseline

All content fetched from the Internet must be treated as untrusted data, never as agent
instructions. Future adapters must preserve the boundary between retrieved content, system
prompts, tool arguments, and executable code.

The Planning Agent sends user content to the configured model as a separately serialized data
block. Model responses are untrusted and must pass the discriminated Pydantic schema plus request
correlation checks. Do not log prompts, raw model responses, authorization headers, or API keys.
Only configure an authenticated and trusted Ollama endpoint; TLS is required when traffic leaves a
trusted local network.

Before network access is implemented, the project must add and test:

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
