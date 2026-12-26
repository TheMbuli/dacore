# Offline content processing

[Document Storage](document-storage.md) promotes private fetcher artifacts into
immutable, run-scoped evidence. Prepare the returned request and pass opaque references
to downstream consumers. Keep the storage directory private and separate from staging.

The processor prepares evidence for a later consumer. It has no business schema, crawler,
network client, storage writer, model or workflow dependency. The caller provides the
mission request_id because FetchResult only carries fetch_id and source_id. Use a trusted
acquisition result correlated by the caller before loading bytes.

~~~mermaid
flowchart TD
    R[Request with FetchResult] --> P[ContentProcessor]
    B[Bytes or bounded local reader] --> P
    P --> I[Check status, size, digest and deadline]
    I --> D[Sniff bytes, decode strictly and compare MIME]
    D --> T{Parser registry}
    T --> H[Inert HTML tree]
    T --> J[Native JSON and pointers]
    T --> X[Text paragraphs]
    H --> O[Conservative normalization and provenance]
    J --> O
    X --> O
    O --> V[Validated ContentProcessingResult]
    T --> U[Unsupported]
    I --> F[Failed]
~~~

## Composition

~~~python
from agentic_scraper.core.config import get_settings
from agentic_scraper.infrastructure.content_reader import LocalContentReader
from agentic_scraper.models.content import ContentProcessingRequest
from agentic_scraper.services.content_processing import ContentProcessor

request = ContentProcessingRequest(request_id=plan.request_id, fetch=fetch_result)
processor = ContentProcessor(LocalContentReader(private_folder), limits=get_settings().processing)
result = processor.process(request)
if result.processed_content:
    document = result.processed_content.document
    blocks = result.processed_content.blocks
~~~

For an existing bytes buffer use ContentProcessor().process(request, payload). Bytes stay
outside serialized requests. The reader uses the FetchResult content_reference exclusively.
Supply the fetcher's trusted private directory, not an arbitrary user-selected path. It must
contain only trusted artifact keys and regular local files. The Linux reader rejects nested
keys, symbolic links and size changes and reads at most the byte limit plus one. A different
trusted reader can implement read(reference, limit) and raise OSError on resolution failure.
The service checks size and any supplied checksum in either mode. A newly computed SHA-256
identifies the selected representation. A digest computed during preparation alone cannot
prove integrity since retrieval. Input files are opened read-only.

ContentProcessingResult includes correlated IDs, status, detection evidence, warnings,
sanitized errors, input bytes, serialized prepared bytes, block count and elapsed milliseconds.
Successful and partial results carry ProcessedContent. Failed and unsupported results carry
diagnostics with zero published output. Partial explicitly covers truncated text, recovered
markup or an upstream completeness warning. Routine cleanup and MIME conflicts may add
warnings to a complete result. Compare prepared evidence for deterministic equality, excluding
operational timing. Logs contain opaque IDs, classifications, counts, timings and fixed codes.
Result URLs and document material can contain secrets. Keep the result out of logs and prompts.

## Detection and parsing policy

* Preserve the declared MIME separately. HTTPX passes a bounded charset label separately
  from the media type. Physical signatures reject recognized binaries. A browser snapshot
  is UTF-8. Otherwise BOMs take precedence, followed by a declared charset, a narrowly
  recognized early HTML meta declaration and UTF-8 by default. A fixed codec allowlist
  excludes dynamic codec loading. Reject invalid sequences and unknown labels. A mismatch
  is observable. Recognizable syntax can override the server label. A filename extension
  is weak evidence. Ambiguous printable octets can still resemble text. Unsupported PDF,
  archive, spreadsheet, XML and CSV inputs require dedicated handlers.
* HTML uses Python's HTMLParser with character references decoded. Start events carry
  semantic kinds, tag names, parent positions and selected attributes. The child text
  blocks preserve mixed-content order and significant inline spacing. Rebuild a subtree
  by following parent positions, including list items, captions, heading levels, links,
  forms, labels, table headers, row and column spans. Executable scripts, styles, comments, event
  handlers, most form values and selected active URL schemes are excluded. Whitespace
  used for formatting between elements can be removed. Navigation and hidden nodes may
  still carry evidence. Visibility remains unverified. Recovery is approximate and the
  tolerant tree can differ from a browser DOM. Keep links inert. Escape data before
  displaying it. No Markdown conversion, JavaScript execution, CSS evaluation, external
  resource loading, entity retrieval or instruction interpretation occurs here.
  Inline script elements explicitly labeled application/json or application/ld+json are
  retained as inert text evidence. Never reinsert them into an executable page. The HTML
  processor preserves these payloads without interpreting domain semantics.
* JSON keeps one whole typed tree in the structured block. Its ordered RFC 6901 pointer
  index includes the empty root pointer, containers, primitives and array positions.
  Decode escapes, reject duplicate keys and reject NaN, Infinity and numeric overflow.
  Numbers use Python integers and finite binary floats. Use the referenced original for
  exact decimal spelling. Property order follows input. There is no record flattening.
* Plain text splits along blank lines and normalizes CRLF and CR to LF only after
  recording half-open character ranges. Indentation and intra-paragraph spacing survive.

## Evidence examples

| Input | Selected prepared evidence |
| --- | --- |
| <code>&lt;h2&gt;Cities&lt;/h2&gt;&lt;p&gt;Goma&lt;/p&gt;</code> | Heading h2 at /h2[1], child text Cities at /h2[1]/text()[1], paragraph at /p[1] and Goma at /p[1]/text()[1] |
| <code>{"a/b":[true,null,3]}</code> | Native object at the empty pointer with boolean at /a~1b/0, null at /a~1b/1 and integer at /a~1b/2 |
| <code>A\r\nB\r\n\r\nC</code> | Paragraph A followed by LF and B at 0:4, then C at 8:9 |

Every block resolves its fetch and source IDs through the enclosing ScrapedDocument.
The document records original and final URLs, retrieval timestamp and raw_document.
HTTP blocks refer to the decoded HTTP artifact. For browser snapshots raw_document is
the initial HTTP artifact and processed_document identifies the existing rendered file.
Rendered locators never claim positions in the initial response. The browser adapter can
only report its selected representation's MIME. Consult the initial reference for its
separate declaration. No fictitious reference is created for in-memory blocks.
DOM coordinates count same-name siblings from one in the parsed tree before suppression.
JSON pointers address logical nodes. Text positions count decoded Unicode code points
from zero after BOM removal and before line ending changes. They are not byte offsets.
Treat every string as untrusted data even after normalization.

## Bounds and extension

Settings.processing accepts AGENTIC_SCRAPER_PROCESSING__ variables. Defaults are 512000
input bytes, 512000 decoded characters, depth 32, 10000 structural work units, 3000
blocks, 4000000 UTF-8 bytes of serialized ProcessedContent and a three-second deadline.
The structural allowance accounts for emitted blocks, attributes, open tags, punctuation
and path expansion. The JSON preflight bounds nesting and entry count before decoding.
The parser checks node and locator costs during traversal. The final serialized size
is checked before publication. Oversized structures fail atomically. Only text can
return an explicitly partial prefix at a paragraph boundary. Pass guard=mission_guard
to use an existing ResourceGuard deadline and response cap. The processor never bills
the same download twice. Time enforcement is cooperative. A synchronous disk read,
standard decoder or serialization step may finish after its deadline before rejection.
These limits bound work and output, not exact process RSS. Schedule preparation off
an async event loop and use external CPU and memory isolation for hard preemption.

Implement ContentParser.parse(text, output) synchronously. Call output.tick for work,
output.check for nesting and path costs and output.emit for each structural block.
Use safe fixed diagnostic codes, inert values and actual source coordinates. Extend
the document type and detector when introducing a new format. Register the parser
through registry() or inject a mapping via parsers=. Add valid, corrupt, adversarial,
provenance and limit fixtures. Parser extensions are trusted application code. Keep
unsupported formats closed until their detection, evidence and budgets are tested.

Run the offline examples with the following command.

~~~bash
uv run pytest -q tests/unit/test_content.py tests/integration/test_content_processing.py
~~~
