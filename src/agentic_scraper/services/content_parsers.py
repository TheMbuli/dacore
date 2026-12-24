"""Offline parsers with shared provenance and structural accounting."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Protocol, TypedDict, Unpack

from pydantic import JsonValue

from agentic_scraper.models.content import (
    BlockKind,
    ContentBlock,
    ContentProvenance,
    ProcessingLimits,
)
from agentic_scraper.models.scraping import DocumentType, FetchMethod, FetchResult
from agentic_scraper.services.access_limits import BudgetExceededError


class ContentParser(Protocol):
    """Parse decoded input synchronously, retaining original coordinates.

    Use one fresh builder per call. Emit in source order, charge non-emitted
    nodes with check(), and raise ValueError for invalid syntax or
    BudgetExceededError for atomic failures. Never resolve external references.
    """

    def parse(self, text: str, output: "BlockBuilder") -> None:
        """Populate only the supplied operation-local builder."""
        ...


class Fields(TypedDict, total=False):
    """Optional block-specific payload."""

    parent: int | None
    text: str
    tag: str
    attributes: tuple[tuple[str, str], ...]
    value: JsonValue
    pointers: tuple[str, ...]


@dataclass
class BlockBuilder:
    """Collect validated nodes in deterministic source order."""

    fetch: FetchResult
    limits: ProcessingLimits
    tick: Callable[[], None]
    blocks: list[ContentBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    title: str | None = None
    partial: bool = False
    nodes: int = 0
    cost: int = 0

    def check(self, depth: int, cost: int = 0) -> None:
        """Bound parser work and total locator expansion."""
        self.tick()
        self.nodes += 1
        self.cost += cost
        if (
            self.nodes > self.limits.max_nodes
            or depth > self.limits.max_depth
            or self.cost > self.limits.max_output_bytes
        ):
            raise BudgetExceededError

    def warn(self, code: str, *, partial: bool = False) -> None:
        """Deduplicate bounded diagnostics."""
        if code not in self.warnings:
            self.warnings.append(code)
        self.partial |= partial

    def emit(self, kind: BlockKind, locator: str, **fields: Unpack[Fields]) -> int:
        """Stamp provenance centrally before handing off a block."""
        self.check(0, len(locator))
        if len(self.blocks) >= self.limits.max_blocks:
            raise BudgetExceededError
        basis = "rendered" if self.fetch.fetch_method == FetchMethod.BROWSER else "http"
        coordinate = ContentProvenance(
            fetch_id=self.fetch.fetch_id,
            source_id=self.fetch.source_id,
            basis=basis,
            locator_type={"structured": "json_pointer", "paragraph": "characters"}.get(kind, "dom")
            if not fields.get("tag")
            else "dom",
            locator=locator,
        )
        index = len(self.blocks)
        self.blocks.append(ContentBlock(position=index, kind=kind, provenance=coordinate, **fields))
        return index


class TextParser:
    """Retain significant spaces and decoded pre-normalization positions."""

    def parse(self, text: str, output: BlockBuilder) -> None:
        """Split on blank lines without treating nonbreaking spaces as whitespace."""
        output.changes.append("normalize_line_endings")
        start = None
        end = 0
        for line in re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", text):
            output.tick()
            if line[0].strip(" \t\r\n"):
                if start is None:
                    start = line.start()
                end = line.start() + len(line[0].rstrip("\r\n"))
            elif start is not None:
                if len(output.blocks) >= output.limits.max_blocks:
                    output.warn("block_limit", partial=True)
                    return
                value = text[start:end].replace("\r\n", "\n").replace("\r", "\n")
                output.emit("paragraph", f"{start}:{end}", text=value)
                start = None


def unique(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    """Reject duplicate keys, including equivalent Unicode escapes."""
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            msg = "duplicate_key"
            raise ValueError(msg)
        result[key] = value
    return result


def number(value: str) -> float:
    """Reject non-finite values and overflow."""
    result = float(value)
    if not math.isfinite(result):
        msg = "invalid_number"
        raise ValueError(msg)
    return result


def pointers(value: JsonValue, path: str, out: BlockBuilder) -> list[str]:
    """Preorder traversal bounded before path strings can fan out."""
    result: list[str] = []

    def visit(item: JsonValue, location: str, depth: int) -> None:
        out.check(depth, len(location))
        result.append(location)
        if isinstance(item, dict):
            for key, child in item.items():
                token = key.replace("~", "~0").replace("/", "~1")
                visit(child, location + "/" + token, depth + 1)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f"{location}/{index}", depth + 1)

    visit(value, path, 0)
    return result


class JSONParser:
    """Parse a whole standard JSON value with unambiguous locations."""

    def preflight(self, text: str, out: BlockBuilder) -> None:
        """Limit the object graph before invoking the standard decoder."""
        depth = 0
        nodes = 1
        quoted = False
        for event in re.finditer(r'\\.|["{},\[\]]', text):
            symbol = event[0]
            if symbol == '"':
                quoted = not quoted
            elif not quoted:
                depth += int(symbol in ("[", "{")) - int(symbol in ("]", "}"))
                nodes += int(symbol in (",", "[", "{"))
                out.tick()
                if depth > out.limits.max_depth or nodes > out.limits.max_nodes:
                    raise BudgetExceededError
        out.tick()

    def parse(self, text: str, output: BlockBuilder) -> None:
        """Preserve the subtree as a native typed value."""
        self.preflight(text, output)
        value: JsonValue = json.loads(
            text, object_pairs_hook=unique, parse_float=number, parse_constant=number
        )
        output.emit("structured", "", value=value, pointers=tuple(pointers(value, "", output)))
        output.changes.append("strict_json")


VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)
EXCLUDE = frozenset({"script", "style"})
ATTRS = frozenset(
    [
        "alt",
        "title",
        "href",
        "lang",
        "scope",
        "rowspan",
        "colspan",
        "headers",
        "id",
        "for",
        "name",
        "placeholder",
        "aria-label",
        "aria-labelledby",
        "aria-describedby",
        "role",
        "type",
        "start",
        "value",
        "datetime",
        "abbr",
        "hidden",
        "summary",
        "dir",
    ]
)
KINDS: dict[str, BlockKind] = {
    **dict.fromkeys(("h1", "h2", "h3", "h4", "h5", "h6"), "heading"),
    "p": "paragraph",
    "li": "item",
    "ol": "list",
    "ul": "list",
    "table": "table",
    "tr": "row",
    "td": "cell",
    "th": "cell",
    "a": "link",
    "caption": "caption",
    "figcaption": "caption",
    "code": "code",
    "pre": "code",
}


@dataclass
class Frame:
    """Track same-name sibling ordinals before cleaning."""

    tag: str
    path: str
    position: int | None
    children: Counter[str] = field(default_factory=Counter)

    def child(self, tag: str) -> str:
        """Generate a path in the tolerant parser tree."""
        self.children[tag] += 1
        return f"{self.path}/{tag}[{self.children[tag]}]"


class Tree(HTMLParser):
    """Track inert HTML elements in document order with bounded open depth."""

    def __init__(self, out: BlockBuilder) -> None:
        """Start with a synthetic root omitted from evidence paths."""
        super().__init__(convert_charrefs=True)
        self.out = out
        self.stack = [Frame("", "", None)]
        self.title_parts: list[str] = []

    def attributes(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> tuple[tuple[str, str], ...]:
        """Retain human-facing metadata without forwarding handler or credential fields."""
        kept = []
        for key, value in attrs:
            self.out.check(len(self.stack))
            if key == "href" and value:
                target = "".join(value.split()).lower()
                if target.startswith(("javascript:", "vbscript:", "data:", "file:")):
                    self.out.warn("excluded_active_link")
                    continue
            if (tag == "meta" and key in {"content", "name", "property", "charset"}) or (
                key in ATTRS and (key != "value" or tag == "li")
            ):
                kept.append((key, value or ""))
        return tuple(kept)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Keep structure, semantic attributes and inert link targets."""
        parent = self.stack[-1]
        path = parent.child(tag)
        self.out.check(len(self.stack), len(path))
        index = None
        data_script = tag == "script" and (dict(attrs).get("type") or "").strip().lower() in {
            "application/ld+json",
            "application/json",
        }
        if (tag in EXCLUDE and not data_script) or parent.tag in EXCLUDE:
            self.out.warn("excluded_active_content")
        else:
            kept = self.attributes(tag, attrs)
            index = self.out.emit(
                KINDS.get(tag, "element"), path, parent=parent.position, tag=tag, attributes=kept
            )
        if tag not in VOID:
            self.stack.append(Frame(tag, path, index))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Retain a self-closing element exactly once."""
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        """Report approximate recovery instead of claiming browser DOM equivalence."""
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                if i != len(self.stack) - 1:
                    self.out.warn("recovered_markup", partial=True)
                del self.stack[i:]
                return
        self.out.warn("recovered_markup", partial=True)

    def handle_data(self, data: str) -> None:
        """Keep meaningful spacing and inert instructions, never script bodies."""
        frame = self.stack[-1]
        if frame.tag in EXCLUDE and frame.position is None:
            return
        path = frame.child("text()")
        if frame.tag == "title":
            self.title_parts.append(data)
        if (
            data.strip(" \t\r\n")
            or frame.tag in {"pre", "code", "textarea"}
            or not any(c in data for c in "\r\n")
        ):
            self.out.emit(
                "text",
                path,
                text=data.replace("\r\n", "\n").replace("\r", "\n"),
                parent=frame.position,
            )

    def handle_comment(self, _data: str) -> None:
        """Account for discarded comments."""
        self.out.warn("excluded_comments")


class HTMLContentParser:
    """Parse fragments without running scripts, style engines, DTDs or linked resources."""

    def parse(self, text: str, output: BlockBuilder) -> None:
        """Use a new standard-library parser per request."""
        if text.count("<") + text.count("&") > output.limits.max_nodes:
            raise BudgetExceededError
        tree = Tree(output)
        tree.feed(text)
        tree.close()
        if len(tree.stack) > 1:
            output.warn("recovered_markup", partial=True)
        output.title = "".join(tree.title_parts).strip() or None
        output.changes.extend(("inert_html", "normalize_line_endings"))
        output.warn("visibility_unverified")


def registry() -> dict[DocumentType, ContentParser]:
    """Provide fresh, replaceable format bindings."""
    return {
        DocumentType.HTML: HTMLContentParser(),
        DocumentType.JSON: JSONParser(),
        DocumentType.PLAIN_TEXT: TextParser(),
    }
