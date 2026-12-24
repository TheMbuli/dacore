"""Validated offline processing contracts and stable evidence coordinates."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, JsonValue, NonNegativeInt, model_validator

from agentic_scraper.models.common import ContractModel
from agentic_scraper.models.scraping import (
    DocumentType,
    FetchMethod,
    FetchResult,
    ScrapedDocument,
)


class ProcessingLimits(ContractModel):
    """Absolute ceilings for one local artifact."""

    max_bytes: Annotated[int, Field(ge=1, le=5_000_000)] = 512000
    max_decoded: Annotated[int, Field(ge=1, le=5_000_000)] = 512000
    max_depth: Annotated[int, Field(ge=1, le=64)] = 32
    max_nodes: Annotated[int, Field(ge=1, le=50000)] = 10000
    max_blocks: Annotated[int, Field(ge=1, le=20000)] = 3000
    max_output_bytes: Annotated[int, Field(ge=1, le=16000000)] = 4000000
    timeout_seconds: Annotated[float, Field(gt=0, le=60, allow_inf_nan=False)] = 3


class ContentProcessingRequest(ContractModel):
    """Correlate a fetch with a mission. Input bytes travel outside serialized state."""

    request_id: UUID
    fetch: FetchResult


class ProcessingStatus(StrEnum):
    """Terminal outcomes, including explicitly incomplete evidence."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


class DetectedContentType(ContractModel):
    """Keep server hints separate from local inference."""

    declared_type: str | None
    detected_type: DocumentType
    method: Literal["signature", "declared", "syntax", "markup", "text", "unsupported", "unknown"]
    encoding: str | None = None


class ContentProvenance(ContractModel):
    """Resolve source URLs and artifact references through the correlated document."""

    fetch_id: UUID
    source_id: UUID
    basis: Literal["http", "rendered"]
    locator_type: Literal["dom", "json_pointer", "characters"]
    locator: str


type BlockKind = Literal[
    "heading",
    "paragraph",
    "list",
    "item",
    "table",
    "row",
    "cell",
    "link",
    "caption",
    "code",
    "element",
    "text",
    "structured",
]


class ContentBlock(ContractModel):
    """Ordered node with an optional parent position and inert structural attributes."""

    position: NonNegativeInt
    kind: BlockKind
    provenance: ContentProvenance
    parent: NonNegativeInt | None = None
    tag: str | None = None
    text: str | None = None
    attributes: tuple[tuple[str, str], ...] = ()
    value: JsonValue = None
    pointers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_parent(self) -> "ContentBlock":
        """Prevent cycles and forward references."""
        if self.parent is not None and self.parent >= self.position:
            msg = "parent must precede its child"
            raise ValueError(msg)
        return self


class ProcessedContent(ContractModel):
    """Reference immutable acquisition data and normalized ordered blocks."""

    document: ScrapedDocument
    method: FetchMethod
    title: str | None = None
    blocks: Annotated[tuple[ContentBlock, ...], Field(min_length=1)]
    sha256: Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
    transformations: tuple[str, ...]

    @model_validator(mode="after")
    def correlate(self) -> "ProcessedContent":
        """Ensure every block belongs to this exact retrieval and representation."""
        for index, block in enumerate(self.blocks):
            p = block.provenance
            if (
                block.position != index
                or p.fetch_id != self.document.fetch_id
                or p.source_id != self.document.source_id
                or (p.basis == "rendered") != (self.method == FetchMethod.BROWSER)
            ):
                msg = "invalid block provenance"
                raise ValueError(msg)
        return self


class ContentProcessingResult(ContractModel):
    """Return safe diagnostics even when no document can be produced."""

    request_id: UUID
    fetch_id: UUID
    source_id: UUID
    status: ProcessingStatus
    detection: DetectedContentType | None = None
    processed_content: ProcessedContent | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    input_bytes: NonNegativeInt
    output_bytes: NonNegativeInt
    block_count: NonNegativeInt
    duration_ms: NonNegativeInt

    @model_validator(mode="after")
    def validate_result(self) -> "ContentProcessingResult":
        """Require coherent outcomes and identity."""
        content = self.processed_content
        if (
            bool(content) != (self.status in {ProcessingStatus.SUCCESS, ProcessingStatus.PARTIAL})
            or bool(self.errors) == bool(content)
            or (self.status == ProcessingStatus.PARTIAL and not self.warnings)
            or (
                content
                and (
                    content.document.fetch_id != self.fetch_id
                    or content.document.source_id != self.source_id
                    or len(content.blocks) != self.block_count
                    or not self.detection
                    or content.document.document_type != self.detection.detected_type
                )
            )
            or (not content and (self.block_count or self.output_bytes))
        ):
            msg = "inconsistent processing result"
            raise ValueError(msg)
        return self
