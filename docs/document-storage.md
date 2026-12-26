# Document Storage

The store promotes private acquisition files to immutable, run-scoped evidence. It
supports recovery without fetching again. The trusted composition root binds the run
UUID, staging directory, root and deployment limits. Each run may contain multiple
requests. request_id identifies the collection mission, fetch_id identifies the
acquisition and source_id retains the source. A derived document has its own document_id.

## Ports and use

[DocumentStore](../src/agentic_scraper/interfaces/document_store.py) extends the existing
ContentReader port. ArtifactSource provides a trusted streaming input. LocalContentReader
implements this boundary for the existing HTTP and browser adapters. The versioned
[StoredDocuments receipt](../src/agentic_scraper/models/storage.py) wraps the existing
ContentProcessingRequest, FetchResult and DocumentReference contracts. It keeps original
and final URL, redirect history, retrieval time, method, MIME, charset, sizes, identity,
checksums, detected format, processing status and evidence relationships. The run ID
comes from the authorized composition root. Never let an agent choose an arbitrary run.

~~~python
import asyncio

from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.content_reader import LocalContentReader
from agentic_scraper.infrastructure.document_store import LocalDocumentStore
from agentic_scraper.interfaces.document_store import DocumentStore
from agentic_scraper.models.content import ContentProcessingRequest
from agentic_scraper.services.content_processing import ContentProcessor

settings = get_settings()
store: DocumentStore = LocalDocumentStore(run_id, settings.storage)
request = ContentProcessingRequest(request_id=request_id, fetch=fetch_result)
saved = await store.save(request, LocalContentReader(staging))
processor = ContentProcessor(store, limits=settings.processing)
result = await asyncio.to_thread(processor.process, saved.request)
receipt = await store.save_processed(result)
if receipt.prepared:
    prepared = await store.load_processed(receipt.prepared)
~~~

Call this example inside an async function with a successful fetch and its trusted
private staging directory. Always process saved.request, whose references identify the
published copies. Staging ownership stays with the caller until publication is confirmed.
No acquisition, processing, retention or workflow scheduling is performed by the store.

| Operation | Behavior |
| --- | --- |
| save(request, source) | Promote one complete acquisition, including both browser inputs |
| metadata(fetch_id) | Recover a correlated snapshot and verify each referenced artifact |
| get(reference) | Read exact bounded bytes after validation |
| exists(reference) | Return false on absence and raise on corruption or policy refusal |
| read(reference, limit) | Synchronous ContentReader port for preparation in a worker |
| save_processed(result) | Publish a preparation or a failure receipt independently |
| load_processed(reference) | Reconstruct validated ProcessedContent and verify provenance |

Async operations move blocking work to asyncio.to_thread. Keep only IDs and opaque
references in future graph state. Reference strings are identifiers, never user paths.

## Layout and transitions

~~~text
data/storage/runs/<run UUID hex>/<fetch UUID hex>/
    raw
    rendered                    optional
    metadata.json
    metadata.sha256
    failure/                    optional unsuccessful preparation
        metadata.json
        metadata.sha256
    prepared/                   successful or explicitly partial preparation
        processed
        metadata.json
        metadata.sha256
~~~

The adapter maps the logical /processed suffix to prepared/processed internally. All
names come from application UUIDs and a fixed set of roles. URLs and external filenames
never select a destination. Each artifact has a byte count, media type when available
and SHA-256 digest. The raw role contains the original HTTP representation. A browser
acquisition additionally retains the separate rendered DOM and prepares that snapshot.
The processed object is the UTF-8 JSON serialization of ProcessedContent. Its checksum
covers those serialized bytes. ProcessedContent.sha256 covers the preparation input.

A new acquisition has a pending status. A preparation failure can publish a failure
receipt with diagnostics and no derived data. The raw and rendered bytes remain
readable. Successful recovery can later publish prepared, which takes precedence over
failure. A second publication of the same stage is a DocumentConflictError. Distinct
sources or refreshes use distinct fetch UUIDs even for identical bytes. No cross-run
deduplication or destructive update is performed.

After restart, bind the same authorized run and call await store.metadata(fetch_id).
Verify request and source identity before reuse. Load the prepared key if present or
resume preparation using the stored request. A conflict should trigger lookup rather
than overwriting evidence. On uncertain completion, check the receipt before retrying.
Do not remove staging artifacts until the acquisition is acknowledged or verified.

## Configuration

Use uv sync --locked. On Linux, use a dedicated service-owned directory with mode 0700
and a trusted local filesystem supporting descriptor-relative open, O_NOFOLLOW, flock,
directory rename and fsync. A missing root is created on first write. Choose an absolute
production path and keep staging separate. Settings.storage accepts the following
environment values, in bytes except ROOT.

| Environment | Default |
| --- | ---: |
| AGENTIC_SCRAPER_STORAGE__ROOT | data/storage |
| AGENTIC_SCRAPER_STORAGE__MAX_DOCUMENT_BYTES | 16000000 |
| AGENTIC_SCRAPER_STORAGE__MAX_RUN_BYTES | 500000000 |
| AGENTIC_SCRAPER_STORAGE__MAX_TOTAL_BYTES | 2000000000 |
| AGENTIC_SCRAPER_STORAGE__RESERVE_BYTES | 100000000 |

The document cap applies to each role. Receipts have a separate 131072 byte bound.
Logical quotas include each payload, metadata, digest and abandoned temporary files.
Writers count existing files under the root lock and check available space before
each write. Use filesystem quotas and monitor available inodes. Directory overhead,
allocation rounding and external writers can also consume capacity. The fetchers'
temporary files are separately provisioned. Capacity scans are linear in file count.

## Consistency and safety

The backend traverses directories by descriptor, rejects symbolic links, nonregular
files, hard-linked evidence, malformed keys, mismatched receipts and foreign scopes.
Restrict access to trusted same-service writers. Keep image mounts and ancestors under
administrative control. File permissions are 0600. Remove URL queries and fragments on
admission, reject authority credentials and avoid retaining arbitrary acquisition messages.
Keep sensitive paths out of acquisition inputs. Receipts, payloads and normalized text
are private untrusted evidence. Never log them, execute them or serve them as active HTML.

A root-wide advisory flock serializes writers across cooperating instances and processes.
Readers hold shared locks. Copy staged files in 65536-byte chunks, enforce exact lengths,
verify optional source checksums and compare SHA-256 against a read-back of the flushed
file. Each new bundle uses private exclusive creation, synchronized members, a validated
JSON receipt and digest sidecar, directory fsync, atomic directory rename and parent
fsync. Raw and rendered bodies publish together. Preparation uses a separate transaction.
Retrieval verifies the size and digest before releasing bytes. Metadata checks stream
all associated artifacts. Explicit byte reads materialize one bounded artifact. JSON
serialization and validation require memory proportional to the prepared representation.

Ordinary failures clean this transaction's unpublished files. A crash before rename
may leave hidden .stage-* directories. Readers ignore them. Review them offline with
writers stopped, after backups. After rename a parent fsync failure, power loss or
cancellation of a thread await may leave an uncertain publication outcome. An executing
thread can finish even after cancellation. Query metadata before retrying. Loss of an
entire bundle can look like absence without a separate inventory. SHA-256 detects damage,
but an administrator able to rewrite both bytes and receipts can also replace digests.
There is no encryption, cleanup daemon, remote object storage or distributed lock.
Protect the deployment with OS isolation, encrypted volumes, backups and retention rules.

## Errors and extensions

DocumentStoreError derives from OSError for compatibility with ContentReader.
DocumentNotFoundError, InvalidReferenceError, DocumentReadError, DocumentWriteError,
DocumentCorruptionError, StorageLimitError, StoragePolicyError and DocumentConflictError
distinguish repair, retry, refusal and capacity decisions. Use the store directly for
recovery diagnostics because ContentProcessor maps reader faults to a safe read code.
Logs contain opaque correlation identifiers, statuses and byte counts only.

A future object-store implementation can implement the same DocumentStore protocol,
retain the run authorization and receipt contract, and use conditional publication of
an immutable manifest after uploading verified blobs. Translate provider failures at
that boundary, enforce byte limits and abort incomplete multipart transfers. Never
assume an opaque ETag equals SHA-256. Run the same isolation, recovery, integrity and
concurrency scenarios before switching adapters.

~~~bash
uv run pytest tests/unit/test_document_store.py tests/integration/test_document_store.py
~~~
