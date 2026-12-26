# Collection Session Management

Collection sessions persist the business metadata of a collection without copying document
contents. The `LocalDocumentStore` remains the source of truth for bytes, checksums and document
manifests. LangGraph remains the source of truth for resumable graph state. SQLite stores the
correlation between those systems and the user's request.

## Architecture

```text
CLI → CollectionSessionService → SessionRepository protocol → SQLiteSessionRepository
                                      │
                                      ├── collection_sessions
                                      └── collection_session_history
```

`CollectionSessionService` owns lifecycle validation. `SQLiteSessionRepository` is an adapter and
can be replaced by an in-memory fake in tests. All SQLite work runs in `asyncio.to_thread`; the
event loop never performs blocking database I/O.

## Lifecycle

```text
CREATED → PLANNING → AWAITING_CLARIFICATION → PLANNING
                  └→ DISCOVERING → SCRAPING → COMPLETED
                                                ├→ PARTIAL_SUCCESS
                                                ├→ FAILED
                                                ├→ CANCELLED
                                                └→ INTERRUPTED
```

Transitions are deterministic and terminal states cannot be changed. Updates use an integer
optimistic version, so a stale writer receives a conflict instead of overwriting a newer state.
Every committed version is retained in `collection_session_history`.

## Persistence

The default database is `data/sessions.sqlite3`. Override it with:

```bash
AGENTIC_SCRAPER_SESSION_DATABASE_PATH=/path/to/sessions.sqlite3
```

The schema is created automatically and currently has schema version `1`. Session payloads contain
structured metadata, opaque document references, statistics and sanitized errors; they never
contain raw document content, API keys, tokens or network clients.

## CLI

Normal collection commands persist a session automatically:

```bash
uv run agentic-scraper "Find universities in Rwanda" --collect
```

Inspection commands do not compose an LLM, search provider, HTTP client or browser:

```bash
uv run agentic-scraper sessions list
uv run agentic-scraper sessions list --status completed --limit 20
uv run agentic-scraper sessions show <session_id>
uv run agentic-scraper sessions status <session_id>
```

There is intentionally no `sessions resume` command yet. The current LangGraph checkpointer used
by the CLI is process-local, so exposing cross-process resume would overstate the guarantees. A
persisted session is recoverable for inspection and correlation, not an exactly-once execution
lease. An unexpected process stop should be represented as `INTERRUPTED` by a future recovery
operation after examining the checkpoint and storage state.

## Security and consistency limits

The SQLite file is a local MVP persistence boundary, not a multi-user authorization system. File
permissions and deployment isolation remain responsible for access control. SQL statements use
parameters, session identifiers are parsed as UUIDs, and document references are validated by the
existing storage contracts. A failed or interrupted session does not delete its document artifacts.
