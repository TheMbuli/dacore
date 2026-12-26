"""Deterministic tests for extraction data contracts."""

from datetime import date
from uuid import uuid4

import pytest

from agentic_scraper.models.extraction import (
    DocumentChunk,
    DocumentLocation,
    EvidenceVerificationStatus,
    ExtractedField,
    ExtractedRecord,
    ExtractionError,
    ExtractionFieldStatus,
    ExtractionLimits,
    ExtractionRequest,
    ExtractionResult,
    ExtractionStatistics,
    ExtractionStatus,
    ExtractionStrategy,
    ExtractionTaskResult,
    FieldEvidence,
    RecordStatus,
)
from agentic_scraper.models.planning import DatasetSchema, DataType, FieldDefinition
from agentic_scraper.models.scraping import DocumentReference

SESSION_ID = uuid4()
DOCUMENT = DocumentReference(storage_key="runs/session/fetch/raw", size_bytes=12)
FOUNDING_YEAR = 1990


def schema() -> DatasetSchema:
    """Build a dynamic university schema fixture."""
    return DatasetSchema(
        name="university",
        description="University records",
        entity_type="university",
        fields=(
            FieldDefinition(
                name="name",
                description="Official name",
                data_type=DataType.STRING,
                required=True,
                nullable=False,
            ),
            FieldDefinition(
                name="founded_year",
                description="Founding year",
                data_type=DataType.INTEGER,
                required=False,
                nullable=True,
            ),
        ),
    )


def field(name: str = "name", value: object = "University A") -> ExtractedField:
    """Build a supported extracted field."""
    return ExtractedField(
        field_name=name,
        value=value,
        status=ExtractionFieldStatus.EXTRACTED,
        strategy=ExtractionStrategy.DETERMINISTIC,
        evidence=(
            FieldEvidence(
                document_reference=DOCUMENT,
                quote="University A",
                verification=EvidenceVerificationStatus.PROPOSED,
            ),
        ),
    )


def record() -> ExtractedRecord:
    """Build a complete record with two schema-compatible values."""
    return ExtractedRecord(
        collection_session_id=SESSION_ID,
        entity_type="university",
        dataset_schema=schema(),
        fields=(field(), field("founded_year", FOUNDING_YEAR)),
        document_references=(DOCUMENT,),
        status=RecordStatus.COMPLETE,
    )


def test_dynamic_record_validates_schema_types_and_provenance() -> None:
    """The existing DatasetSchema remains the source of truth for field values."""
    candidate = record()
    assert candidate.fields[1].value == FOUNDING_YEAR
    assert candidate.document_references == (DOCUMENT,)

    with pytest.raises(ValueError, match="incompatible"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="university",
            dataset_schema=schema(),
            fields=(field("founded_year", "nineteen ninety"),),
            document_references=(DOCUMENT,),
        )


def test_missing_and_explicit_null_are_distinct() -> None:
    """Missing information is not silently converted to null or a false value."""
    missing = ExtractedField(
        field_name="name",
        status=ExtractionFieldStatus.MISSING,
        strategy=ExtractionStrategy.HYBRID,
    )
    explicit_null = ExtractedField(
        field_name="founded_year",
        status=ExtractionFieldStatus.EXTRACTED,
        explicit_null=True,
        strategy=ExtractionStrategy.HYBRID,
    )
    assert missing.value is None
    assert explicit_null.explicit_null is True

    with pytest.raises(ValueError, match="candidate_values"):
        ExtractedField(
            field_name="name",
            value="A",
            status=ExtractionFieldStatus.AMBIGUOUS,
            strategy=ExtractionStrategy.LLM,
        )


def test_chunk_offsets_are_unicode_codepoint_half_open_ranges() -> None:
    """Chunk offsets are deterministic and must cover exactly the declared content."""
    chunk = DocumentChunk(
        document_reference=DOCUMENT,
        ordinal=0,
        content="Université",
        location=DocumentLocation(start_offset=10, end_offset=20),
    )
    assert chunk.location is not None
    assert chunk.location.offset_unit == "unicode_codepoint"

    with pytest.raises(ValueError, match="offsets"):
        DocumentChunk(
            document_reference=DOCUMENT,
            ordinal=0,
            content="short",
            location=DocumentLocation(start_offset=0, end_offset=2),
        )

    with pytest.raises(ValueError, match="together"):
        DocumentLocation(start_offset=1)
    with pytest.raises(ValueError, match="greater"):
        DocumentLocation(start_offset=3, end_offset=2)


def test_extraction_request_rejects_duplicate_documents() -> None:
    """A request cannot schedule the same opaque document reference twice."""
    with pytest.raises(ValueError, match="unique"):
        ExtractionRequest(
            collection_session_id=SESSION_ID,
            dataset_schema=schema(),
            document_references=(DOCUMENT, DOCUMENT),
        )


@pytest.mark.parametrize(
    ("data_type", "value"),
    [
        (DataType.FLOAT, 1.5),
        (DataType.BOOLEAN, False),
        (DataType.DATE, date(2024, 1, 1)),
        (DataType.URL, "https://example.org"),
        (DataType.LIST, ("one", "two")),
    ],
)
def test_dynamic_schema_supports_declared_scalar_types(data_type: DataType, value: object) -> None:
    """Dynamic schemas accept each supported extraction type without domain models."""
    dynamic = DatasetSchema(
        name="dynamic",
        description="Dynamic fixture",
        entity_type="entity",
        fields=(
            FieldDefinition(
                name="value",
                description="Value",
                data_type=data_type,
                required=False,
                nullable=True,
            ),
        ),
    )
    extracted = ExtractedRecord(
        collection_session_id=SESSION_ID,
        entity_type="entity",
        dataset_schema=dynamic,
        fields=(
            ExtractedField(
                field_name="value",
                value=value,
                status=ExtractionFieldStatus.EXTRACTED,
                strategy=ExtractionStrategy.DETERMINISTIC,
            ),
        ),
    )
    assert extracted.fields[0].value == value


def test_record_rejects_unknown_duplicate_and_unrelated_evidence() -> None:
    """Record field names and proof references remain correlated to the schema."""
    with pytest.raises(ValueError, match="unknown"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="university",
            dataset_schema=schema(),
            fields=(field("unknown"),),
        )

    with pytest.raises(ValueError, match="entity_type"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="company",
            dataset_schema=schema(),
        )
    with pytest.raises(ValueError, match="required"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="university",
            dataset_schema=schema(),
            fields=(
                ExtractedField(
                    field_name="founded_year",
                    value=FOUNDING_YEAR,
                    status=ExtractionFieldStatus.EXTRACTED,
                    strategy=ExtractionStrategy.DETERMINISTIC,
                ),
            ),
            status=RecordStatus.COMPLETE,
        )
    with pytest.raises(ValueError, match="unique"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="university",
            dataset_schema=schema(),
            fields=(field(), field()),
        )
    unrelated = DocumentReference(storage_key="runs/other/fetch/raw", size_bytes=1)
    with pytest.raises(ValueError, match="record document"):
        ExtractedRecord(
            collection_session_id=SESSION_ID,
            entity_type="university",
            dataset_schema=schema(),
            fields=(
                ExtractedField(
                    field_name="name",
                    value="A",
                    status=ExtractionFieldStatus.EXTRACTED,
                    strategy=ExtractionStrategy.LLM,
                    evidence=(FieldEvidence(document_reference=unrelated, quote="A"),),
                ),
            ),
            document_references=(DOCUMENT,),
        )


def test_field_state_validation_rejects_incoherent_values() -> None:
    """Status, explicit null and candidate values must agree."""
    with pytest.raises(ValueError, match="missing"):
        ExtractedField(
            field_name="name",
            value="A",
            status=ExtractionFieldStatus.MISSING,
            strategy=ExtractionStrategy.LLM,
        )


def test_request_limits_and_task_result_invariants() -> None:
    """Request and task contracts reject inconsistent resource and result counters."""
    second_document = DocumentReference(storage_key="runs/session/fetch/other", size_bytes=1)
    with pytest.raises(ValueError, match="max_documents"):
        ExtractionRequest(
            collection_session_id=SESSION_ID,
            dataset_schema=schema(),
            document_references=(DOCUMENT, second_document),
            limits=ExtractionLimits(max_documents=1),
        )
    task_id = uuid4()
    stats = ExtractionStatistics(
        documents_processed=1,
        tasks_executed=1,
        records_extracted=0,
        tasks_failed=0,
        fields_missing=0,
        errors=0,
    )
    with pytest.raises(ValueError, match="records"):
        ExtractionTaskResult(
            task_id=task_id,
            status=ExtractionStatus.COMPLETED,
            strategy=ExtractionStrategy.LLM,
            statistics=stats,
        )
    error = ExtractionError(error_type="parse", message="bad input", recoverable=False)
    failed_stats = stats.model_copy(update={"errors": 1})
    with pytest.raises(ValueError, match="tasks_failed"):
        ExtractionTaskResult(
            task_id=task_id,
            status=ExtractionStatus.FAILED,
            errors=(error,),
            strategy=ExtractionStrategy.LLM,
            statistics=failed_stats,
        )


def test_extraction_result_reconciles_global_statistics() -> None:
    """Global counters cannot drift from the canonical task results."""
    task = ExtractionTaskResult(
        task_id=uuid4(),
        status=ExtractionStatus.NO_RECORDS,
        strategy=ExtractionStrategy.DETERMINISTIC,
        statistics=ExtractionStatistics(
            documents_processed=1,
            tasks_executed=1,
            records_extracted=0,
            tasks_failed=0,
            fields_missing=0,
            errors=0,
        ),
    )
    with pytest.raises(ValueError, match="statistics"):
        ExtractionResult(
            collection_session_id=SESSION_ID,
            status=ExtractionStatus.NO_RECORDS,
            task_results=(task,),
            statistics=ExtractionStatistics(
                documents_processed=0,
                tasks_executed=1,
                records_extracted=0,
                tasks_failed=0,
                fields_missing=0,
                errors=0,
            ),
        )
    with pytest.raises(ValueError, match="null"):
        ExtractedField(
            field_name="name",
            value="A",
            explicit_null=True,
            status=ExtractionFieldStatus.EXTRACTED,
            strategy=ExtractionStrategy.LLM,
        )
    with pytest.raises(ValueError, match="not-applicable"):
        ExtractedField(
            field_name="name",
            value="A",
            status=ExtractionFieldStatus.NOT_APPLICABLE,
            strategy=ExtractionStrategy.LLM,
        )


def test_extraction_result_aggregates_task_records_without_duplication() -> None:
    """Task records are canonical and global statistics reconcile from task results."""
    candidate = record()
    task = ExtractionTaskResult(
        task_id=uuid4(),
        status=ExtractionStatus.COMPLETED,
        records=(candidate,),
        strategy=ExtractionStrategy.DETERMINISTIC,
        statistics=ExtractionStatistics(
            documents_processed=1,
            tasks_executed=1,
            records_extracted=1,
            tasks_failed=0,
            fields_missing=0,
            errors=0,
        ),
    )
    result = ExtractionResult(
        collection_session_id=SESSION_ID,
        status=ExtractionStatus.COMPLETED,
        task_results=(task,),
        statistics=ExtractionStatistics(
            documents_processed=1,
            tasks_executed=1,
            records_extracted=1,
            tasks_failed=0,
            fields_missing=0,
            errors=0,
        ),
    )
    assert result.records == (candidate,)
    assert result.document_references == (DOCUMENT,)
    assert "task_results" in result.model_dump(mode="json")
    assert "records" not in result.model_dump(mode="json")
