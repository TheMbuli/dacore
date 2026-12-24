"""Deterministic, bounded format inference for offline evidence."""

import codecs
import re
from pathlib import PurePosixPath
from typing import Literal

from agentic_scraper.models.content import DetectedContentType
from agentic_scraper.models.scraping import DocumentType as Format
from agentic_scraper.models.scraping import FetchMethod, FetchResult

BINARY = (
    b"%PDF-",
    b"PK\x03\x04",
    b"\x89PNG",
    b"\xff\xd8\xff",
    b"\x1f\x8b",
    b"GIF8",
    b"\x7fELF",
    b"\xd0\xcf\x11\xe0",
)
TAGS = frozenset(
    [
        "html",
        "head",
        "title",
        "body",
        "p",
        "div",
        "section",
        "article",
        "nav",
        "table",
        "ul",
        "ol",
        "li",
        "tr",
        "td",
        "th",
        "a",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "main",
        "img",
        "figure",
        "script",
        "style",
        "pre",
        "form",
        "header",
        "footer",
        "span",
        "br",
        "label",
        "link",
        "meta",
        "input",
        "code",
        "aside",
        "strong",
        "em",
        "button",
        "dl",
        "blockquote",
    ]
)


def charset(data: bytes, fetch: FetchResult) -> str:
    """Use BOMs and a closed list of non-executable text codecs."""
    if fetch.fetch_method == FetchMethod.BROWSER:
        return "utf-8-sig"
    for bom, encoding in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF8, "utf-8-sig"),
    ):
        if data.startswith(bom):
            return encoding
    name = fetch.declared_charset
    if not name and fetch.content_type == "text/html":
        match = re.search(
            rb"""<meta\s+charset\s*=\s*["']?([a-z0-9._-]+)""", data[:1024], re.IGNORECASE
        )
        if match:
            name = match[1].decode("ascii")
    return {
        "utf8": "utf-8",
        "utf-8": "utf-8",
        "us-ascii": "ascii",
        "ascii": "ascii",
        "iso-8859-1": "latin-1",
        "latin1": "latin-1",
        "windows-1252": "cp1252",
        "cp1252": "cp1252",
        "utf-16le": "utf-16-le",
        "utf-16be": "utf-16-be",
    }.get((name or "utf-8").lower(), "unknown")


def intended(mime: str | None) -> Format:
    """Map declarations without promoting them to evidence."""
    if mime in {"text/html", "application/xhtml+xml"}:
        return Format.HTML
    if mime == "application/json" or (mime or "").endswith("+json"):
        return Format.JSON
    if mime == "text/plain":
        return Format.PLAIN_TEXT
    return Format.UNKNOWN


def classify(text: str, fetch: FetchResult, encoding: str) -> DetectedContentType:
    """Prefer syntax to metadata. An extension only resolves weak text evidence."""
    mime = fetch.content_type
    hint = intended(
        mime or (fetch.content_reference.content_type if fetch.content_reference else None)
    )
    url = fetch.final_url or fetch.original_url
    suffix = PurePosixPath(url.path or "").suffix.lower()
    sample = text.lstrip()
    tag = re.match(r"<([a-zA-Z][a-zA-Z0-9-]*)(?=[\s/>])", sample)
    kind = Format.UNKNOWN
    method: Literal["syntax", "markup", "declared", "unsupported", "unknown", "text"] = "unknown"
    if (
        sample.startswith(("{", "["))
        or sample.rstrip() in {"true", "false", "null"}
        or re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", sample.strip())
        or (
            sample.startswith('"')
            and (sample.rstrip().endswith('"') or hint == Format.JSON or suffix == ".json")
        )
    ):
        kind, method = Format.JSON, "syntax"
    elif (
        sample.lower().startswith("<!doctype html")
        or (tag and tag[1].lower() in TAGS)
        or (
            hint == Format.HTML
            and (
                sample.startswith("<!--")
                or (
                    not sample.startswith("<")
                    and re.search(r"<[a-zA-Z][a-zA-Z0-9-]*(?=[\s/>])", sample)
                )
            )
        )
    ):
        kind, method = Format.HTML, "markup"
    elif sample.startswith("<") or mime in {
        "text/csv",
        "application/pdf",
        "application/xml",
        "text/xml",
    }:
        method = "unsupported"
    elif hint == Format.JSON:
        kind, method = hint, "declared"
    elif (
        hint in {Format.PLAIN_TEXT, Format.HTML}
        or suffix == ".txt"
        or (mime in {None, "application/octet-stream"} and any(c.isalpha() for c in sample))
    ):
        kind, method = Format.PLAIN_TEXT, "text"
    return DetectedContentType(
        declared_type=mime, detected_type=kind, method=method, encoding=encoding
    )
