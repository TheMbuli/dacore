"""Provider-independent contracts for future structured document extraction."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import Field, HttpUrl, TypeAdapter, model_validator

from agentic_scraper.models.common import ContractModel, NonEmptyText, PositiveInt
from agentic_scraper.models.planning import DatasetSchema, DataType
from agentic_scraper.models.scraping import DocumentReference  # noqa: TC001 - Pydantic resolves the field type

ScalarValue = str | int | float | bool | date
ExtractedValue = ScalarValue | tuple[ScalarValue, ...] | None


class ExtractionFieldStatus(StrEnum):
    """Semantic state of one field candidate."""

    EXTRACTED = "extracted"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    CONFLICTING = "conflicting"
    INVALID = "invalid"
    NOT_APPLICABLE = "not_applicable"


class ExtractionStrategy(StrEnum):
    """Declared extraction approach; implementations are outside this contract layer."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    HYBRID = "hybrid"
    TABLE = "table"
    JSON = "json"
    CSV = "csv"
    RULE = "rule"


class ExtractionStatus(StrEnum):
    """Terminal status of a task or complete extraction run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    NO_RECORDS = "no_records"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RecordStatus(StrEnum):
    """Structural state of one candidate record, not final business validation."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    CANDIDATE = "candidate"
    REJECTED = "rejected"


class EvidenceVerificationStatus(StrEnum):
    """Whether an evidence locator has been checked by a later verifier."""

    PROPOSED = "proposed"
    VERIFIED = "verified"


class ExtractionLimits(ContractModel):
    """Conservative resource limits carried by extraction requests."""

    max_documents: PositiveInt = 100
    max_tasks: PositiveInt = 500
    max_records: PositiveInt = 10_000
    max_fields_per_record: PositiveInt = 500
    max_evidence_chars: PositiveInt = 10_000


class ExtractionContextItem(ContractModel):
    """Small scalar context item; document contents do not belong in request context."""

    key: Annotated[str, Field(min_length=1, max_length=128)]
    value: Annotated[str, Field(max_length=2_000)]


class DocumentLocation(ContractModel):
    """Reproducible character-based location using half-open offsets."""

    offset_unit: Literal["unicode_codepoint"] = "unicode_codepoint"
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    page: int | None = Field(default=None, ge=1)
    line: int | None = Field(default=None, ge=1)
    column: int | None = Field(default=None, ge=1)
    table_cell: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    json_path: Annotated[str, Field(min_length=1, max_length=1_024)] | None = None

    @model_validator(mode="after")
    def validate_offsets(self) -> DocumentLocation:
        """Require both endpoints and a non-inverted half-open range."""
        if (self.start_offset is None) != (self.end_offset is None):
            msg = "start_offset and end_offset must be provided together"
            raise ValueError(msg)
        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.end_offset < self.start_offset
        ):
            msg = "end_offset must be greater than or equal to start_offset"
            raise ValueError(msg)
        return self


class DocumentChunk(ContractModel):
    """A future segmentation unit with explicit, character-based offsets."""

    chunk_id: UUID = Field(default_factory=uuid4)
    document_reference: DocumentReference
    source_id: UUID | None = None
    ordinal: int = Field(ge=0)
    content: Annotated[str, Field(min_length=1, max_length=1_000_000)]
    location: DocumentLocation | None = None
    metadata: tuple[ExtractionContextItem, ...] = ()

    @model_validator(mode="after")
    def validate_content_location(self) -> DocumentChunk:
        """Ensure a chunk's explicit range matches its content length."""
        if self.location and self.location.start_offset is not None:
            end_offset = self.location.end_offset
            if end_offset is not None and end_offset - self.location.start_offset != len(
                self.content
            ):
                msg = "chunk offsets must match content length"
                raise ValueError(msg)
        return self


class FieldEvidence(ContractModel):
    """Document-grounded support proposed or verified for an extracted value."""

    document_reference: DocumentReference
    chunk_id: UUID | None = None
    quote: Annotated[str, Field(min_length=1, max_length=10_000)]
    location: DocumentLocation | None = None
    source_id: UUID | None = None
    table_cell: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    json_path: Annotated[str, Field(min_length=1, max_length=1_024)] | None = None
    verification: EvidenceVerificationStatus = EvidenceVerificationStatus.PROPOSED


class ExtractedField(ContractModel):
    """One dynamically named schema field and its extraction metadata."""

    field_name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    value: ExtractedValue = None
    original_value: ExtractedValue = None
    status: ExtractionFieldStatus
    explicit_null: bool = False
    transformations: tuple[NonEmptyText, ...] = ()
    evidence: tuple[FieldEvidence, ...] = ()
    strategy: ExtractionStrategy
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_values: tuple[ScalarValue, ...] = ()

    @model_validator(mode="after")
    def validate_value_state(self) -> ExtractedField:
        """Keep missing, explicit null, and concrete values semantically distinct."""
        if self.explicit_null and self.value is not None:
            msg = "explicit_null fields must have a null value"
            raise ValueError(msg)
        if self.status is ExtractionFieldStatus.MISSING and (
            self.value is not None or self.explicit_null or self.evidence
        ):
            msg = "missing fields cannot contain a value or evidence"
            raise ValueError(msg)
        if self.status is ExtractionFieldStatus.NOT_APPLICABLE and self.value is not None:
            msg = "not-applicable fields cannot contain a value"
            raise ValueError(msg)
        if (
            self.status
            in {
                ExtractionFieldStatus.AMBIGUOUS,
                ExtractionFieldStatus.CONFLICTING,
            }
            and not self.candidate_values
        ):
            msg = "ambiguous or conflicting fields require candidate_values"
            raise ValueError(msg)
        return self


class ExtractedRecord(ContractModel):
    """A candidate business record that may remain incomplete or rejected."""

    record_id: UUID = Field(default_factory=uuid4)
    collection_session_id: UUID
    entity_type: NonEmptyText
    dataset_schema: DatasetSchema
    fields: tuple[ExtractedField, ...] = ()
    document_references: tuple[DocumentReference, ...] = ()
    anomalies: tuple[NonEmptyText, ...] = ()
    status: RecordStatus = RecordStatus.CANDIDATE

    @model_validator(mode="after")
    def validate_against_schema(self) -> ExtractedRecord:
        """Reject unknown or duplicate fields and enforce declared scalar types."""
        if self.entity_type != self.dataset_schema.entity_type:
            msg = "record entity_type does not match dataset schema"
            raise ValueError(msg)
        definitions = {field.name: field for field in self.dataset_schema.fields}
        names = [field.field_name for field in self.fields]
        if len(names) != len(set(names)):
            msg = "record fields must be unique"
            raise ValueError(msg)
        unknown = set(names).difference(definitions)
        if unknown:
            msg = f"record contains unknown fields: {', '.join(sorted(unknown))}"
            raise ValueError(msg)
        document_set = set(self.document_references)
        for field in self.fields:
            definition = definitions[field.field_name]
            if field.value is not None and not _value_matches_type(
                field.value, definition.data_type
            ):
                msg = f"field value is incompatible with schema type: {field.field_name}"
                raise ValueError(msg)
            if any(evidence.document_reference not in document_set for evidence in field.evidence):
                msg = "field evidence must reference a record document"
                raise ValueError(msg)
        required = {field.name for field in self.dataset_schema.fields if field.required}
        extracted = {
            field.field_name
            for field in self.fields
            if field.status is ExtractionFieldStatus.EXTRACTED
        }
        if self.status is RecordStatus.COMPLETE and not required.issubset(extracted):
            msg = "complete records must contain all required extracted fields"
            raise ValueError(msg)
        return self


class ExtractionRequest(ContractModel):
    """Input boundary for future extraction orchestration."""

    collection_session_id: UUID
    dataset_schema: DatasetSchema
    document_references: tuple[DocumentReference, ...] = Field(min_length=1)
    constraints: tuple[ExtractionContextItem, ...] = ()
    limits: ExtractionLimits = Field(default_factory=ExtractionLimits)
    context: tuple[ExtractionContextItem, ...] = ()

    @model_validator(mode="after")
    def validate_documents(self) -> ExtractionRequest:
        """Reject duplicate document references at the extraction boundary."""
        if len(self.document_references) != len(set(self.document_references)):
            msg = "extraction document references must be unique"
            raise ValueError(msg)
        if len(self.document_references) > self.limits.max_documents:
            msg = "extraction documents exceed max_documents"
            raise ValueError(msg)
        return self


class ExtractionTask(ContractModel):
    """One document-scoped extraction unit, capable of producing many records."""

    task_id: UUID = Field(default_factory=uuid4)
    collection_session_id: UUID
    document_reference: DocumentReference
    dataset_schema: DatasetSchema
    chunk_id: UUID | None = None
    strategy: ExtractionStrategy = ExtractionStrategy.HYBRID
    constraints: tuple[ExtractionContextItem, ...] = ()


class ExtractionError(ContractModel):
    """Sanitized, structured extraction failure without raw document contents."""

    error_type: NonEmptyText
    message: NonEmptyText
    task_id: UUID | None = None
    document_reference: DocumentReference | None = None
    field_name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")] | None = None
    recoverable: bool


class ExtractionStatistics(ContractModel):
    """Measured aggregate counts for extraction tasks."""

    documents_processed: int = Field(ge=0)
    tasks_executed: int = Field(ge=0)
    records_extracted: int = Field(ge=0)
    tasks_failed: int = Field(ge=0)
    fields_missing: int = Field(ge=0)
    errors: int = Field(ge=0)
    llm_input_tokens: int | None = Field(default=None, ge=0)
    llm_output_tokens: int | None = Field(default=None, ge=0)


class ExtractionTaskResult(ContractModel):
    """Result of one task; its records are canonical and not duplicated globally."""

    task_id: UUID
    status: ExtractionStatus
    records: tuple[ExtractedRecord, ...] = ()
    errors: tuple[ExtractionError, ...] = ()
    strategy: ExtractionStrategy
    statistics: ExtractionStatistics

    @model_validator(mode="after")
    def validate_task_statistics(self) -> ExtractionTaskResult:
        """Reconcile task statistics with its canonical records and errors."""
        if self.statistics.tasks_executed != 1:
            msg = "one task result must report tasks_executed=1"
            raise ValueError(msg)
        if self.statistics.records_extracted != len(self.records):
            msg = "records_extracted must match task records"
            raise ValueError(msg)
        if self.statistics.errors != len(self.errors):
            msg = "error count must match task errors"
            raise ValueError(msg)
        if self.statistics.tasks_failed != int(self.status is ExtractionStatus.FAILED):
            msg = "tasks_failed must match task status"
            raise ValueError(msg)
        self._validate_status()
        return self

    def _validate_status(self) -> None:
        if self.status is ExtractionStatus.COMPLETED and not self.records:
            msg = "completed tasks must contain records"
            raise ValueError(msg)
        if self.status is ExtractionStatus.NO_RECORDS and self.records:
            msg = "no-records tasks cannot contain records"
            raise ValueError(msg)
        if self.status is ExtractionStatus.FAILED and not self.errors:
            msg = "failed tasks must contain errors"
            raise ValueError(msg)


class ExtractionResult(ContractModel):
    """Global extraction result with task records as the single canonical record store."""

    collection_session_id: UUID
    status: ExtractionStatus
    task_results: tuple[ExtractionTaskResult, ...] = ()
    errors: tuple[ExtractionError, ...] = ()
    statistics: ExtractionStatistics

    @property
    def records(self) -> tuple[ExtractedRecord, ...]:
        """Flatten task records without duplicating them in serialized state."""
        return tuple(record for task in self.task_results for record in task.records)

    @property
    def document_references(self) -> tuple[DocumentReference, ...]:
        """Return unique document references preserved by extracted records."""
        references: list[DocumentReference] = []
        for record in self.records:
            for reference in record.document_references:
                if reference not in references:
                    references.append(reference)
        return tuple(references)

    @model_validator(mode="after")
    def validate_aggregate_statistics(self) -> ExtractionResult:
        """Reconcile aggregate counters and prevent duplicate task or record identifiers."""
        task_ids = [task.task_id for task in self.task_results]
        if len(task_ids) != len(set(task_ids)):
            msg = "extraction task identifiers must be unique"
            raise ValueError(msg)
        records = self.records
        record_ids = [record.record_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            msg = "extracted record identifiers must be unique"
            raise ValueError(msg)
        if any(record.collection_session_id != self.collection_session_id for record in records):
            msg = "record collection_session_id does not match extraction result"
            raise ValueError(msg)
        expected = ExtractionStatistics(
            documents_processed=sum(
                task.statistics.documents_processed for task in self.task_results
            ),
            tasks_executed=sum(task.statistics.tasks_executed for task in self.task_results),
            records_extracted=len(records),
            tasks_failed=sum(task.statistics.tasks_failed for task in self.task_results),
            fields_missing=sum(task.statistics.fields_missing for task in self.task_results),
            errors=len(self.errors) + sum(len(task.errors) for task in self.task_results),
        )
        if self.statistics != expected:
            msg = "extraction statistics do not match task results"
            raise ValueError(msg)
        if self.status is ExtractionStatus.COMPLETED and not records:
            msg = "completed extraction must contain records"
            raise ValueError(msg)
        if self.status is ExtractionStatus.NO_RECORDS and records:
            msg = "no-records extraction cannot contain records"
            raise ValueError(msg)
        return self


def _value_matches_type(  # noqa: C901, PLR0911 - explicit schema type contract
    value: ExtractedValue, data_type: DataType
) -> bool:
    """Check a JSON-compatible extracted value against one planning schema type."""
    if value is None:
        return True
    if data_type is DataType.STRING:
        return isinstance(value, str)
    if data_type is DataType.INTEGER:
        return type(value) is int
    if data_type is DataType.FLOAT:
        return type(value) in {int, float}
    if data_type is DataType.BOOLEAN:
        return type(value) is bool
    if data_type is DataType.DATE:
        return isinstance(value, date)
    if data_type is DataType.URL:
        if not isinstance(value, str):
            return False
        try:
            TypeAdapter(HttpUrl).validate_python(value)
        except ValueError:
            return False
        return True
    if data_type is DataType.LIST:
        return isinstance(value, tuple)
    return False
