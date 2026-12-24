"""Local evidence fixtures and defensive parser tests."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ContentProcessingResult,
    ProcessingLimits,
    ProcessingStatus,
)
from agentic_scraper.models.scraping import ChecksumAlgorithm, DocumentReference, DocumentType
from agentic_scraper.services.access_limits import ResourceGuard
from agentic_scraper.services.content_processing import ContentProcessor
from tests.unit.test_scraping_models import make_budget, make_failed_fetch, make_successful_fetch

if TYPE_CHECKING:
    from agentic_scraper.services.content_parsers import BlockBuilder


def job(
    data: bytes, mime: str | None = "text/plain", encoding: str | None = None
) -> ContentProcessingRequest:
    """Build a validated acquisition with exact size and digest."""
    fetch = make_successful_fetch()
    reference = DocumentReference(
        storage_key="fixture",
        size_bytes=len(data),
        content_type=mime,
        checksum_algorithm=ChecksumAlgorithm.SHA256,
        checksum=hashlib.sha256(data).hexdigest(),
    )

    updated = fetch.model_copy(
        update={
            "content_reference": reference,
            "content_type": mime,
            "size_bytes": len(data),
            "declared_charset": encoding,
        }
    )
    return ContentProcessingRequest(request_id=fetch.source_id, fetch=updated)


@pytest.mark.parametrize(
    ("data", "mime"),
    [
        (b"letters", "application/x-test"),
        (b"123-456", "application/octet-stream"),
        (b"field,other", "text/csv"),
        (b"field,other", "text/xml"),
        (b"GIF89a", "text/html"),
    ],
)
def test_unknown(data: bytes, mime: str) -> None:
    """Refuse formats with insufficient evidence."""
    assert process(data, mime).status == ProcessingStatus.UNSUPPORTED


def test_html_boundaries() -> None:
    """Drop executable link schemes but preserve their labels."""
    data = (
        b'<meta charset="windows-1252"><p>\x80</p><br/><a href="java&#x09;script:evil()">Read</a>'
    )
    result = process(data, "text/html")
    assert result.processed_content
    assert "€" in result.processed_content.model_dump_json()
    assert "evil" not in result.model_dump_json()
    assert "Read" in result.model_dump_json()
    assert "excluded_active_link" in result.warnings
    assert process(b"<script>only()</script>", "text/html").errors
    assert process(b"<h1>Unclosed", "text/html").status == ProcessingStatus.PARTIAL
    assert process(b"<div/>", "text/html").processed_content


def test_bom_and_json() -> None:
    """Prefer physical markers and ignore delimiters inside strings."""
    result = process(b'\xef\xbb\xbf{"name":"[,]"}', "application/json", "latin1")
    assert "charset_conflict" in result.warnings
    assert process(b"null\n").processed_content
    assert process(b'"hello"').processed_content
    assert process(b'"\xff"', "application/json").errors
    assert process(b'{"a":"\\ud800"}', "application/json").errors
    assert process(b"123.25").processed_content
    assert process(b"plain", "text/html").warnings


def test_correlation() -> None:
    """Validate evidence at both block and document boundaries."""
    content = process(b"<h1>Name</h1>").processed_content
    assert content
    root = content.blocks[0]
    with pytest.raises(ValidationError, match="parent"):
        type(root).model_validate(root.model_dump() | {"parent": 0})
    with pytest.raises(ValidationError, match="provenance"):
        type(content).model_validate(content.model_dump() | {"blocks": content.blocks[::-1]})


def test_complexity() -> None:
    """Bound locator amplification and attribute counts."""
    for data in (b"<img a b c d e>", b"&&&&&<br>", b"<div><div><p>x</p></div></div>"):
        reply = ContentProcessor(limits=ProcessingLimits(max_nodes=4)).process(
            job(data, "text/html"), data
        )
        assert reply.errors == ("resource_limit",)
    data = b'{"' + b"k" * 50 + b'":[1,2,3,4]}'
    reply = ContentProcessor(limits=ProcessingLimits(max_output_bytes=100)).process(job(data), data)
    assert reply.errors == ("resource_limit",)


def process(
    data: bytes, mime: str | None = None, encoding: str | None = None
) -> ContentProcessingResult:
    """Prepare the fixture in memory."""
    return ContentProcessor().process(job(data, mime, encoding), data)


@pytest.mark.parametrize(
    ("data", "mime", "kind"),
    [
        (b'{"data":[]}', "text/html", DocumentType.JSON),
        (b"<p>Bob</p>", "application/json", DocumentType.HTML),
        (b"<!doctype html><title>A</title>", None, DocumentType.HTML),
        (b"true", "application/json", DocumentType.JSON),
        (b"Text only", None, DocumentType.PLAIN_TEXT),
        ("Example".encode("utf-16"), "text/plain", DocumentType.PLAIN_TEXT),
        ("Example".encode("utf-32"), "text/plain", DocumentType.PLAIN_TEXT),
        (b'{"x":2}', "application/ld+json", DocumentType.JSON),
    ],
)
def test_detect(data: bytes, mime: str | None, kind: DocumentType) -> None:
    """Separate declarations from actual syntax."""
    result = process(data, mime)
    assert result.processed_content
    assert result.detection
    assert result.detection.detected_type == kind
    assert result.detection.declared_type == mime
    assert ContentProcessingResult.model_validate_json(result.model_dump_json()) == result


def test_structure() -> None:
    """Keep nesting, headings, labels, captions, complex headers and inert links."""
    data = (
        "<!doctype html><html><head><title>Métro</title><style>secret()</style></head>"
        "<body><nav><a href='/a'>Home</a></nav><!--note--><h1>Ville</h1><h2>Réseau</h2>"
        "<p>Salut <strong>à tous</strong></p><ul><li>bus</li></ul><table><caption>Tarifs</caption>"
        "<tr><th colspan='2'>Prix</th></tr><tr><td>1</td><td>2</td></tr></table>"
        "<form><label>Nom</label><input type='password' value='secret()'/></form>"
        "<script src='https://private.invalid'>secret()</script><pre>  x\\n  y</pre></body></html>"
    ).encode()
    result = process(data, "text/plain")
    content = result.processed_content
    assert content
    assert content.title == "Métro"
    assert result.status == ProcessingStatus.SUCCESS
    assert result.warnings
    assert "secret()" not in result.model_dump_json()
    assert {"heading", "paragraph", "link", "list", "item", "table", "caption", "cell", "code"} <= {
        b.kind for b in content.blocks
    }
    assert ("colspan", "2") in next(b for b in content.blocks if b.tag == "th").attributes
    assert ("href", "/a") in next(b for b in content.blocks if b.tag == "a").attributes
    assert "Nom" in [b.text for b in content.blocks]
    assert content.sha256 == hashlib.sha256(data).hexdigest()
    assert len({b.provenance.locator for b in content.blocks}) == result.block_count
    assert all(b.provenance.fetch_id == result.fetch_id for b in content.blocks)
    assert all(b.provenance.source_id == result.source_id for b in content.blocks)
    assert all(b.provenance.locator_type == "dom" for b in content.blocks)
    assert all(b.provenance.basis == "http" for b in content.blocks)
    assert [b.position for b in content.blocks] == list(range(result.block_count))


def test_partial() -> None:
    """Report broken closing structure and semantic prefix truncation."""
    malformed = process(b"<div><p>hello</div></p>")
    assert malformed.status == ProcessingStatus.PARTIAL
    data = b"  hello\r\n  world\r\n\r\nAgain"
    result = ContentProcessor(limits=ProcessingLimits(max_blocks=1)).process(job(data), data)
    assert result.status == ProcessingStatus.PARTIAL
    assert result.processed_content
    block = result.processed_content.blocks[0]
    assert block.text == "  hello\n  world"
    assert block.provenance.locator == "0:16"
    assert result.warnings


def test_json() -> None:
    """Keep exact JSON types, array order and RFC 6901 escaping."""
    data = b'{"a/b":{"~x":[true,false,null,3,3.5,"\\\\n"]},"":{}}'
    content = process(data, "application/json").processed_content
    assert content
    block = content.blocks[0]
    assert block.value == {"a/b": {"~x": [True, False, None, 3, 3.5, "\\n"]}, "": {}}
    assert block.pointers[0] == ""
    assert "/a~1b/~0x/0" in block.pointers
    assert "/" in block.pointers


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1,"a":2}',
        b'{"x":NaN}',
        b"[Infinity]",
        b"[1e999]",
        b"[1,]",
        b"{",
        b"undefined",
        b'{"a":}',
    ],
)
def test_invalid(data: bytes) -> None:
    """Never reinterpret rejected JSON as ordinary paragraphs."""
    result = process(data, "application/json")
    assert result.status == ProcessingStatus.FAILED
    assert result.errors
    assert not result.processed_content


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.7",
        b"PK\x03\x04",
        b"\x00binary",
        b"<?xml version='1.0'?><foo/>",
        b"\x7fELF",
        b"<svg/>",
    ],
)
def test_binary(data: bytes) -> None:
    """Reject unsupported bytes even when the declared MIME is misleading."""
    result = process(data, "text/html")
    assert result.status == ProcessingStatus.UNSUPPORTED
    assert not result.block_count


@pytest.mark.parametrize(
    ("data", "limits"),
    [
        (b"hello", ProcessingLimits(max_bytes=2)),
        (b"hello", ProcessingLimits(max_decoded=2)),
        (b"hello", ProcessingLimits(max_output_bytes=2)),
        (b"[[[1]]]", ProcessingLimits(max_depth=2)),
        (b"[1,2,3,4]", ProcessingLimits(max_nodes=2)),
        (b"<p><em>x</em></p>", ProcessingLimits(max_depth=1)),
        (b"<p>x</p>", ProcessingLimits(max_blocks=1)),
        (b"<p>x</p>", ProcessingLimits(max_output_bytes=1)),
    ],
)
def test_budget(data: bytes, limits: ProcessingLimits) -> None:
    """Never expose half a JSON subtree or a dangling block."""
    result = ContentProcessor(limits=limits).process(job(data), data)
    assert result.status == ProcessingStatus.FAILED
    assert result.errors == ("resource_limit",)
    assert not result.output_bytes


def test_clock() -> None:
    """Share a deadline with acquisition without recharging the byte counters."""
    guard = ResourceGuard(make_budget(), lambda: 0)
    guard.end = 0
    result = ContentProcessor(guard=guard).process(job(b"ok"), b"ok")
    assert result.errors
    assert not guard.downloaded.total()


def test_access(caplog: pytest.LogCaptureFixture) -> None:
    """Fail closed on untrusted bytes and keep log messages independent of payloads."""
    caplog.set_level(logging.INFO)
    request = job(b"secret")
    processor = ContentProcessor()
    assert processor.process(request, b"wrong!").errors
    assert processor.process(request, b"short").errors
    assert processor.process(request).errors
    failed = request.model_copy(update={"fetch": make_failed_fetch()})
    assert processor.process(failed).errors
    assert process(b"  ").errors
    assert process(b"\xff").errors
    assert process(b"text", "text/plain", "unknown").errors
    assert "secret" not in caplog.text
    assert "wrong!" not in caplog.text


class Replacement:
    """Supply a deterministic custom format handler."""

    def parse(self, text: str, output: BlockBuilder) -> None:
        """Demonstrate registry replacement."""
        output.emit("paragraph", f"0:{len(text)}", text=text.upper())


def test_non_executable_metadata() -> None:
    """Preserve metadata as inert evidence and discard runnable handlers."""
    html = (
        b'<html><head><meta name="description" content="Route">'
        b'<script type="application/ld+json">{"a":42}</script></head>'
        b'<body><p onclick="private()">Text</p></body></html>'
    )
    result = process(html, "text/html")
    assert result.processed_content
    assert ("content", "Route") in result.processed_content.blocks[2].attributes
    assert '{"a":42}' in [block.text for block in result.processed_content.blocks]
    assert "private()" not in result.model_dump_json()


def test_registry() -> None:
    """A parser can change without modifying the service."""
    processor = ContentProcessor(parsers={DocumentType.PLAIN_TEXT: Replacement()})
    result = processor.process(job(b"hello"), b"hello")
    assert result.processed_content
    assert result.processed_content.blocks[0].text == "HELLO"
    with pytest.raises(ValidationError):
        ContentProcessingResult.model_validate(result.model_dump() | {"block_count": 0})
    assert (
        ContentProcessor(parsers={}).process(job(b"hi"), b"hi").status
        == ProcessingStatus.UNSUPPORTED
    )
