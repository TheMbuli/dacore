"""Offline preparation of a single verified representation."""

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from time import monotonic
from typing import Never, Protocol
from uuid import uuid5

from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ContentProcessingResult,
    DetectedContentType,
    ProcessedContent,
    ProcessingLimits,
    ProcessingStatus,
)
from agentic_scraper.models.scraping import (
    UNVERIFIED_TYPE,
    DocumentReference,
    DocumentType,
    FetchMethod,
    FetchStatus,
    ScrapedDocument,
)
from agentic_scraper.services.access_limits import BudgetExceededError, ResourceGuard
from agentic_scraper.services.content_detection import BINARY, charset, classify, intended
from agentic_scraper.services.content_parsers import BlockBuilder, ContentParser, registry


class ContentReader(Protocol):
    """Resolve a trusted key to at most limit plus one bytes."""

    def read(self, reference: DocumentReference, limit: int) -> bytes:
        """Return original bytes unchanged or raise OSError."""
        ...


class RejectedContentError(ValueError):
    """Safe error with no remote values."""


def reject(reason: str) -> Never:
    """Stop without exposing input text or exception details."""
    raise RejectedContentError(reason)


@dataclass
class Operation:
    """Private single-call accounting with no input bytes in the result."""

    request: ContentProcessingRequest
    builder: BlockBuilder
    start: float
    detection: DetectedContentType | None = None
    size: int = 0
    output: int = 0

    def finish(
        self, *, content: ProcessedContent | None = None, error: str | None = None
    ) -> ContentProcessingResult:
        """Report only identifiers, bounded counters and predefined classifications."""
        fetch = self.request.fetch
        status = ProcessingStatus.PARTIAL if self.builder.partial else ProcessingStatus.SUCCESS
        if error:
            status = (
                ProcessingStatus.UNSUPPORTED
                if error == "unsupported_format"
                else ProcessingStatus.FAILED
            )
        result = ContentProcessingResult(
            request_id=self.request.request_id,
            fetch_id=fetch.fetch_id,
            source_id=fetch.source_id,
            status=status,
            detection=self.detection,
            processed_content=content,
            warnings=tuple(self.builder.warnings),
            errors=(error,) if error else (),
            input_bytes=self.size,
            output_bytes=self.output if content else 0,
            block_count=len(content.blocks) if content else 0,
            duration_ms=int((monotonic() - self.start) * 1000),
        )
        logging.getLogger(__name__).info(
            "processing fetch=%s source=%s status=%s parser=%s in=%d out=%d "
            "blocks=%d ms=%d error=%s warnings=%s",
            fetch.fetch_id,
            fetch.source_id,
            status,
            self.detection.detected_type if self.detection else None,
            result.input_bytes,
            result.output_bytes,
            result.block_count,
            result.duration_ms,
            error,
            ",".join(result.warnings) or "none",
        )
        return result

    def limited(self, *, expired: bool) -> ContentProcessingResult:
        """Identify the most specific threshold hit without returning unsafe fragments."""
        if expired:
            self.builder.warn("deadline")
        elif not self.builder.warnings or self.builder.warnings[-1] not in {
            "input_limit",
            "decoded_limit",
            "output_limit",
        }:
            self.builder.warn("structure_limit")
        return self.finish(error="resource_limit")

    def decode(self, data: bytes) -> str:
        """Fail closed on binaries, control codes and invalid encodings."""
        fetch = self.request.fetch
        self.detection = DetectedContentType(
            declared_type=fetch.content_type, detected_type=DocumentType.UNKNOWN, method="unknown"
        )
        if data.startswith(BINARY):
            self.detection = DetectedContentType(
                declared_type=fetch.content_type,
                detected_type=DocumentType.UNKNOWN,
                method="signature",
            )
            reject("unsupported_format")
        encoding = charset(data, fetch)
        if encoding == "unknown":
            reject("unsupported_charset")
        self.detection = self.detection.model_copy(update={"encoding": encoding})
        text = data.decode(encoding)
        if not text.strip():
            reject("empty_content")
        if len(text) > self.builder.limits.max_decoded:
            self.builder.warn("decoded_limit")
            raise BudgetExceededError
        if any((ord(c) < ord(" ") or c == chr(127)) and c not in "\n\t\r\f" for c in text):
            reject("unsupported_format")
        self.detection = classify(text, fetch, encoding)
        if fetch.content_type and intended(fetch.content_type) != self.detection.detected_type:
            self.builder.warn("media_type_mismatch")
        if (
            fetch.declared_charset
            and encoding.startswith("utf")
            and encoding.removesuffix("-sig").replace("-", "")
            != fetch.declared_charset.lower().replace("-", "").removesuffix("sig")
        ):
            self.builder.warn("charset_conflict")
        return text

    def prepare(
        self, data: bytes, parsers: Mapping[DocumentType, ContentParser]
    ) -> ProcessedContent:
        """Keep the HTTP artifact and the selected representation distinct."""
        fetch = self.request.fetch
        ref = fetch.content_reference
        if not ref or not fetch.final_url or not fetch.fetch_method:
            reject("missing_reference")
        if len(data) != ref.size_bytes or (
            ref.checksum_algorithm
            and hashlib.new(ref.checksum_algorithm.value, data).hexdigest() != ref.checksum
        ):
            reject("integrity_error")
        text = self.decode(data)
        if self.detection is None:
            reject("unsupported_format")
        kind = self.detection.detected_type
        if kind == DocumentType.UNKNOWN or kind not in parsers:
            reject("unsupported_format")
        self.builder.tick()
        parsers[kind].parse(text, self.builder)
        if not self.builder.blocks:
            reject("empty_content")
        if any(w != UNVERIFIED_TYPE for w in fetch.warnings):
            self.builder.warn("acquisition_warning", partial=True)
        if fetch.fetch_method == FetchMethod.BROWSER:
            self.builder.changes.insert(0, "browser_snapshot")
        document = ScrapedDocument(
            document_id=uuid5(fetch.fetch_id, hashlib.sha256(data).hexdigest()),
            source_id=fetch.source_id,
            fetch_id=fetch.fetch_id,
            original_url=fetch.original_url,
            final_url=fetch.final_url,
            content_type=fetch.initial_content_reference.content_type
            if fetch.initial_content_reference
            else fetch.content_type,
            document_type=kind,
            retrieved_at=fetch.retrieved_at,
            raw_document=fetch.initial_content_reference or ref,
            processed_document=ref if fetch.initial_content_reference else None,
            warnings=tuple(self.builder.warnings),
        )
        prepared = ProcessedContent(
            document=document,
            method=fetch.fetch_method,
            title=self.builder.title,
            blocks=tuple(self.builder.blocks),
            sha256=hashlib.sha256(data).hexdigest(),
            transformations=tuple(self.builder.changes),
        )
        self.output = len(prepared.model_dump_json().encode())
        if self.output > self.builder.limits.max_output_bytes:
            self.builder.warn("output_limit")
            raise BudgetExceededError
        self.builder.tick()
        return prepared


class ContentProcessor:
    """Route bounded offline input to a replaceable set of format handlers."""

    def __init__(
        self,
        reader: ContentReader | None = None,
        *,
        limits: ProcessingLimits | None = None,
        parsers: Mapping[DocumentType, ContentParser] | None = None,
        guard: ResourceGuard | None = None,
    ) -> None:
        """Share a mission deadline and response ceiling without recharging downloads."""
        self.reader = reader
        self.limits = limits or ProcessingLimits()
        self.parsers = dict(parsers) if parsers is not None else registry()
        self.guard = guard

    def acquire(self, op: Operation, content: bytes | None, limit: int) -> bytes:
        """Refuse oversized or uncorrelated inputs before opening a file."""
        fetch = op.request.fetch
        ref = fetch.content_reference
        if fetch.status != FetchStatus.SUCCEEDED or not ref:
            reject("fetch_unavailable")
        op.builder.tick()
        if ref.size_bytes > limit or op.size > limit:
            op.builder.warn("input_limit")
            raise BudgetExceededError
        if content is None:
            if self.reader is None:
                reject("reader_required")
            content = self.reader.read(ref, limit)
            op.size = len(content)
            if op.size > limit:
                raise BudgetExceededError
        return content

    def expired(self, end: float) -> bool:
        """Honor the stricter of the local and injected mission deadlines."""
        return monotonic() >= end or (
            self.guard is not None and self.guard.clock() >= self.guard.end
        )

    def process(
        self, request: ContentProcessingRequest, content: bytes | None = None
    ) -> ContentProcessingResult:
        """Read a verified artifact or directly supplied bytes, returning sanitized diagnostics."""
        fetch = request.fetch
        start = monotonic()
        end = start + self.limits.timeout_seconds
        limit = self.limits.max_bytes
        if self.guard:
            limit = min(limit, self.guard.budget.max_response_bytes)

        def tick() -> None:
            if self.expired(end):
                raise BudgetExceededError

        op = Operation(
            request,
            BlockBuilder(fetch, self.limits, tick),
            start,
            size=len(content) if content is not None else fetch.size_bytes or 0,
        )
        try:
            data = self.acquire(op, content, limit)
            return op.finish(content=op.prepare(data, self.parsers))
        except BudgetExceededError:
            return op.limited(expired=self.expired(end))
        except RejectedContentError as exc:
            return op.finish(error=str(exc))
        except UnicodeError:
            return op.finish(error="invalid_encoding")
        except OSError:
            return op.finish(error="read_error")
        except (ValueError, RecursionError, AssertionError, OverflowError):
            return op.finish(error="invalid_content")
