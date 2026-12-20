"""Tests for provider-independent scraping data contracts."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from pydantic import ValidationError

from agentic_scraper.models.discovery import (
    DiscoveredSource,
    DiscoveryResult,
    DiscoverySourceType,
    DiscoveryStatus,
    SearchQuery,
    SearchResult,
)
from agentic_scraper.models.planning import (
    CollectionConstraints,
    OperationalLimits,
    UserCollectionConstraints,
)
from agentic_scraper.models.scraping import (
    ChecksumAlgorithm,
    DocumentMetadata,
    DocumentReference,
    DocumentType,
    FetchMethod,
    FetchRequest,
    FetchResult,
    FetchStatus,
    ScrapedDocument,
    ScrapingBudget,
    ScrapingError,
    ScrapingErrorCode,
    ScrapingRequest,
    ScrapingResult,
    ScrapingStatistics,
    ScrapingStatus,
    ScrapingStopReason,
    SourceScrapingLimits,
)

REQUEST_ID = UUID("12345678-1234-5678-1234-567812345678")
SCRAPING_ID = UUID("22345678-1234-5678-1234-567812345678")
SOURCE_ID = UUID("32345678-1234-5678-1234-567812345678")
SECOND_SOURCE_ID = UUID("42345678-1234-5678-1234-567812345678")
QUERY_ID = UUID("52345678-1234-5678-1234-567812345678")
RESULT_ID = UUID("62345678-1234-5678-1234-567812345678")
FETCH_ID = UUID("72345678-1234-5678-1234-567812345678")
SECOND_FETCH_ID = UUID("82345678-1234-5678-1234-567812345678")
DOCUMENT_ID = UUID("92345678-1234-5678-1234-567812345678")
PARENT_DOCUMENT_ID = UUID("a2345678-1234-5678-1234-567812345678")
STARTED_AT = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
DISCOVERED_AT = STARTED_AT + timedelta(minutes=1)
RETRIEVED_AT = STARTED_AT + timedelta(minutes=2)
COMPLETED_AT = STARTED_AT + timedelta(minutes=3)
CONTENT_SIZE = 11
SOURCE_PAGE_LIMIT = 2


def make_source(
    source_id: UUID = SOURCE_ID,
    url: str = "https://example.org/data",
) -> DiscoveredSource:
    """Build one deterministic discovered source."""
    return DiscoveredSource(
        source_id=source_id,
        url=url,
        canonical_url=url,
        source_type=DiscoverySourceType.HTML_PAGE,
        discovery_queries=(QUERY_ID,),
        search_result_ids=(RESULT_ID,),
        discovered_at=DISCOVERED_AT,
    )


def make_budget(
    *,
    per_source_limits: tuple[SourceScrapingLimits, ...] = (),
) -> ScrapingBudget:
    """Build a representative bounded scraping budget."""
    return ScrapingBudget(
        max_pages=10,
        max_requests=20,
        max_duration_seconds=60,
        max_total_download_bytes=1_000_000,
        max_response_bytes=100_000,
        max_concurrent_requests=2,
        max_depth=2,
        max_retries=1,
        per_source_limits=per_source_limits,
    )


def make_constraints(max_pages: int = 20) -> CollectionConstraints:
    """Build collection constraints containing a system page limit."""
    return CollectionConstraints(
        user=UserCollectionConstraints(),
        operational=OperationalLimits(max_sources=10, max_pages=max_pages),
    )


def make_reference(
    storage_key: str = "raw/source/document.html",
    size_bytes: int = CONTENT_SIZE,
) -> DocumentReference:
    """Build one content-addressable storage reference."""
    return DocumentReference(
        storage_key=storage_key,
        size_bytes=size_bytes,
        content_type="text/html",
        checksum="a" * 64,
        checksum_algorithm=ChecksumAlgorithm.SHA256,
    )


def make_error(
    *,
    source_id: UUID = SOURCE_ID,
    fetch_id: UUID = FETCH_ID,
    error_code: ScrapingErrorCode = ScrapingErrorCode.NETWORK_ERROR,
) -> ScrapingError:
    """Build one sanitized fetch error."""
    return ScrapingError(
        error_code=error_code,
        message="The resource could not be retrieved.",
        source_id=source_id,
        fetch_id=fetch_id,
        retryable=True,
        occurred_at=RETRIEVED_AT,
    )


def make_successful_fetch(
    *,
    source_id: UUID = SOURCE_ID,
    fetch_id: UUID = FETCH_ID,
    url: str = "https://example.org/data",
) -> FetchResult:
    """Build one successful technical retrieval result."""
    return FetchResult(
        fetch_id=fetch_id,
        source_id=source_id,
        original_url=url,
        final_url=url,
        status=FetchStatus.SUCCEEDED,
        http_status=200,
        content_type="text/html",
        size_bytes=CONTENT_SIZE,
        duration_ms=100,
        fetch_method=FetchMethod.HTTP,
        retrieved_at=RETRIEVED_AT,
        content_reference=make_reference(storage_key=f"raw/{source_id}/{fetch_id}.html"),
    )


def make_failed_fetch(
    *,
    source_id: UUID = SOURCE_ID,
    fetch_id: UUID = FETCH_ID,
    status: FetchStatus = FetchStatus.FAILED,
) -> FetchResult:
    """Build one retrieval result without an HTTP response."""
    return FetchResult(
        fetch_id=fetch_id,
        source_id=source_id,
        original_url="https://example.org/data",
        status=status,
        http_status=None,
        duration_ms=50,
        fetch_method=None if status is FetchStatus.SKIPPED else FetchMethod.HTTP,
        retrieved_at=RETRIEVED_AT,
        error=make_error(source_id=source_id, fetch_id=fetch_id),
    )


def make_document(fetch: FetchResult | None = None) -> ScrapedDocument:
    """Build a document preserving the successful fetch provenance."""
    successful = fetch or make_successful_fetch()
    assert successful.final_url is not None
    assert successful.content_reference is not None
    return ScrapedDocument(
        document_id=DOCUMENT_ID,
        source_id=successful.source_id,
        fetch_id=successful.fetch_id,
        original_url=successful.original_url,
        final_url=successful.final_url,
        content_type=successful.content_type,
        document_type=DocumentType.HTML,
        retrieved_at=successful.retrieved_at,
        raw_document=successful.content_reference,
        processed_document=DocumentReference(
            storage_key="processed/source/document.txt",
            size_bytes=8,
            content_type="text/plain",
        ),
        metadata=(DocumentMetadata(name="language", value="en"),),
    )


def make_statistics(  # noqa: PLR0913 - explicit counters make test cases readable
    *,
    sources_received: int = 1,
    sources_processed: int = 1,
    requests_attempted: int = 1,
    successful_fetches: int = 1,
    failed_fetches: int = 0,
    skipped_fetches: int = 0,
    cancelled_fetches: int = 0,
    skipped_sources: int = 0,
    documents_created: int = 1,
    total_download_bytes: int = CONTENT_SIZE,
) -> ScrapingStatistics:
    """Build deterministic execution statistics."""
    return ScrapingStatistics(
        sources_received=sources_received,
        sources_processed=sources_processed,
        requests_attempted=requests_attempted,
        successful_fetches=successful_fetches,
        failed_fetches=failed_fetches,
        skipped_fetches=skipped_fetches,
        cancelled_fetches=cancelled_fetches,
        skipped_sources=skipped_sources,
        documents_created=documents_created,
        total_download_bytes=total_download_bytes,
        duration_ms=1_000,
    )


def make_completed_result() -> ScrapingResult:
    """Build one complete scraping result."""
    fetch = make_successful_fetch()
    return ScrapingResult(
        request_id=REQUEST_ID,
        scraping_id=SCRAPING_ID,
        status=ScrapingStatus.COMPLETED,
        fetch_results=(fetch,),
        documents=(make_document(fetch),),
        statistics=make_statistics(),
        stop_reason=ScrapingStopReason.OBJECTIVE_REACHED,
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
    )


def test_scraping_request_accepts_discovery_sources_without_copying_plan() -> None:
    """Selected discovery sources and collection constraints should cross the boundary intact."""
    source = make_source()
    discovery = DiscoveryResult(
        request_id=REQUEST_ID,
        sources=(source,),
        executed_queries=(
            SearchQuery(
                query_id=QUERY_ID,
                query="example data",
                max_results=10,
            ),
        ),
        search_results=(
            SearchResult(
                result_id=RESULT_ID,
                query_id=QUERY_ID,
                title="Example data",
                url=source.url,
                rank=1,
                provider="test-provider",
                retrieved_at=DISCOVERED_AT,
            ),
        ),
        status=DiscoveryStatus.COMPLETED,
        started_at=STARTED_AT,
        completed_at=DISCOVERED_AT,
    )
    request = ScrapingRequest(
        request_id=discovery.request_id,
        scraping_id=SCRAPING_ID,
        sources=discovery.sources,
        budget=make_budget(
            per_source_limits=(SourceScrapingLimits(source_id=SOURCE_ID, max_pages=2),)
        ),
        constraints=make_constraints(),
        created_at=RETRIEVED_AT,
    )

    assert request.sources[0] is source
    assert request.request_id == discovery.request_id
    assert "dataset_schema" not in request.model_dump()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sources": (make_source(), make_source())}, "source identifiers must be unique"),
        ({"created_at": STARTED_AT}, "after every source discovery"),
        ({"constraints": make_constraints(max_pages=5)}, "operational limit"),
        (
            {
                "sources": (
                    make_source(),
                    make_source(SECOND_SOURCE_ID, "https://example.net/data"),
                ),
                "constraints": CollectionConstraints(
                    user=UserCollectionConstraints(),
                    operational=OperationalLimits(max_sources=1, max_pages=20),
                ),
            },
            "sources exceed",
        ),
        (
            {
                "budget": make_budget(
                    per_source_limits=(
                        SourceScrapingLimits(source_id=SECOND_SOURCE_ID, max_pages=1),
                    )
                )
            },
            "unknown source identifiers",
        ),
    ],
)
def test_scraping_request_rejects_broken_mission_constraints(
    changes: dict[str, object], message: str
) -> None:
    """Mission boundaries should reject duplicate, future, unknown, and relaxed inputs."""
    values = {
        "request_id": REQUEST_ID,
        "scraping_id": SCRAPING_ID,
        "sources": (make_source(),),
        "budget": make_budget(),
        "constraints": make_constraints(),
        "created_at": RETRIEVED_AT,
        **changes,
    }
    with pytest.raises(ValidationError, match=message):
        ScrapingRequest.model_validate(values)


def test_scraping_budget_supports_global_and_stricter_per_source_limits() -> None:
    """Per-source limits should remain subordinate to global hard bounds."""
    budget = make_budget(
        per_source_limits=(
            SourceScrapingLimits(
                source_id=SOURCE_ID,
                max_pages=2,
                max_requests=3,
                max_download_bytes=10_000,
                max_depth=1,
            ),
        )
    )

    assert budget.per_source_limits[0].max_pages == SOURCE_PAGE_LIMIT


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"max_pages": 21}, "max_pages must not exceed max_requests"),
        ({"max_response_bytes": 1_000_001}, "max_response_bytes"),
        (
            {"per_source_limits": (SourceScrapingLimits(source_id=SOURCE_ID, max_depth=3),)},
            "source max_depth",
        ),
        (
            {
                "per_source_limits": (
                    SourceScrapingLimits(source_id=SOURCE_ID, max_pages=1),
                    SourceScrapingLimits(source_id=SOURCE_ID, max_requests=1),
                )
            },
            "identifiers must be unique",
        ),
        (
            {"per_source_limits": (SourceScrapingLimits(source_id=SOURCE_ID, max_pages=11),)},
            "source max_pages",
        ),
        (
            {"per_source_limits": (SourceScrapingLimits(source_id=SOURCE_ID, max_requests=21),)},
            "source max_requests",
        ),
        (
            {
                "per_source_limits": (
                    SourceScrapingLimits(source_id=SOURCE_ID, max_download_bytes=1_000_001),
                )
            },
            "source max_download_bytes",
        ),
    ],
)
def test_scraping_budget_rejects_incoherent_limits(values: dict[str, object], message: str) -> None:
    """Nested and aggregate budget limits should remain internally coherent."""
    base = make_budget().model_dump()
    with pytest.raises(ValidationError, match=message):
        ScrapingBudget.model_validate({**base, **values})


def test_source_limits_require_a_bound_and_enough_requests() -> None:
    """An empty or request-starved source policy should be rejected."""
    with pytest.raises(ValidationError, match="at least one"):
        SourceScrapingLimits(source_id=SOURCE_ID)
    with pytest.raises(ValidationError, match="source max_pages"):
        SourceScrapingLimits(source_id=SOURCE_ID, max_pages=2, max_requests=1)


def test_fetch_request_preserves_expected_and_navigation_metadata() -> None:
    """Nested fetches should identify their parent and pre-fetch content assumptions."""
    request = FetchRequest(
        request_id=REQUEST_ID,
        source_id=SOURCE_ID,
        url="https://example.org/page/2",
        expected_content_type="text/html",
        expected_document_type=DiscoverySourceType.HTML_PAGE,
        timeout_seconds=10,
        max_response_bytes=100_000,
        depth=1,
        parent_document_id=PARENT_DOCUMENT_ID,
    )

    assert request.expected_document_type is DiscoverySourceType.HTML_PAGE
    assert request.parent_document_id == PARENT_DOCUMENT_ID


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"url": "ftp://example.org/file"}, "URL"),
        ({"depth": 0, "parent_document_id": PARENT_DOCUMENT_ID}, "root fetch"),
        ({"depth": 1, "parent_document_id": None}, "nested fetch"),
    ],
)
def test_fetch_request_rejects_invalid_urls_and_navigation(
    changes: dict[str, object], message: str
) -> None:
    """Only HTTP(S) URLs and coherent depth provenance should be accepted."""
    values = {
        "request_id": REQUEST_ID,
        "source_id": SOURCE_ID,
        "url": "https://example.org/data",
        "timeout_seconds": 10,
        "max_response_bytes": 100_000,
        **changes,
    }
    with pytest.raises(ValidationError, match=message):
        FetchRequest.model_validate(values)


def test_document_reference_validates_checksum_and_opaque_key() -> None:
    """Stored content should use a safe opaque key and a verifiable digest."""
    reference = make_reference()

    assert reference.checksum_algorithm is ChecksumAlgorithm.SHA256
    assert reference.size_bytes == CONTENT_SIZE


@pytest.mark.parametrize(
    "storage_key",
    [
        "/absolute/file",
        "../file",
        "C:\\private\\file",
        "https://signed.example/file?x=1",
    ],
)
def test_document_reference_rejects_sensitive_location_shapes(storage_key: str) -> None:
    """Storage references should not embed absolute paths, traversal, or temporary URLs."""
    with pytest.raises(ValidationError, match="opaque relative key"):
        DocumentReference(storage_key=storage_key, size_bytes=1)


def test_document_reference_rejects_incomplete_or_wrong_checksum() -> None:
    """Checksum metadata should be complete and match its declared algorithm."""
    with pytest.raises(ValidationError, match="provided together"):
        DocumentReference(storage_key="raw/file", size_bytes=1, checksum="a" * 64)
    with pytest.raises(ValidationError, match="length"):
        DocumentReference(
            storage_key="raw/file",
            size_bytes=1,
            checksum="a" * 64,
            checksum_algorithm=ChecksumAlgorithm.SHA512,
        )


def test_fetch_result_supports_success_and_network_failure_without_http_status() -> None:
    """HTTP-free failures should remain distinct from successful stored content."""
    successful = make_successful_fetch()
    failed = make_failed_fetch()

    assert successful.content_reference is not None
    assert failed.http_status is None
    assert failed.error is not None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"content_reference": None}, "content reference"),
        ({"error": make_error()}, "must not contain an error"),
        ({"size_bytes": CONTENT_SIZE + 1}, "size must match"),
        ({"fetch_method": None}, "fetch method"),
        (
            {
                "content_reference": make_reference().model_copy(
                    update={"content_type": "application/json"}
                )
            },
            "media types must match",
        ),
        ({"http_status": 99}, "greater than or equal to 100"),
    ],
)
def test_fetch_result_rejects_incoherent_success(changes: dict[str, object], message: str) -> None:
    """A successful envelope should agree with its content and transport metadata."""
    values = {**make_successful_fetch().model_dump(), **changes}
    with pytest.raises(ValidationError, match=message):
        FetchResult.model_validate(values)


def test_fetch_result_rejects_uncorrelated_failure() -> None:
    """A fetch error must identify the same source and operation as its result."""
    result = make_failed_fetch().model_dump()
    result["error"] = make_error(fetch_id=SECOND_FETCH_ID)
    with pytest.raises(ValidationError, match="fetch_id does not match"):
        FetchResult.model_validate(result)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"error": None}, "require an error"),
        ({"content_reference": make_reference()}, "must not expose"),
        (
            {"status": FetchStatus.SKIPPED, "fetch_method": FetchMethod.HTTP},
            "must not report a fetch method",
        ),
        (
            {"error": make_error(source_id=SECOND_SOURCE_ID)},
            "source_id does not match",
        ),
        (
            {
                "error": make_error().model_copy(
                    update={"occurred_at": RETRIEVED_AT + timedelta(seconds=1)}
                )
            },
            "on or before",
        ),
    ],
)
def test_fetch_result_rejects_incoherent_non_success(
    changes: dict[str, object], message: str
) -> None:
    """Non-success outcomes should retain only a correlated sanitized error."""
    values = {**make_failed_fetch().model_dump(), **changes}
    with pytest.raises(ValidationError, match=message):
        FetchResult.model_validate(values)


def test_scraped_document_preserves_raw_and_processed_provenance() -> None:
    """Prepared content should never replace the immutable raw document reference."""
    document = make_document()

    assert document.raw_document.storage_key.startswith("raw/")
    assert document.processed_document is not None
    assert document.processed_document.storage_key.startswith("processed/")


def test_scraped_document_supports_unknown_type_and_missing_metadata() -> None:
    """Unknown factual metadata should remain absent rather than fabricated."""
    fetch = make_successful_fetch()
    assert fetch.content_reference is not None
    document = ScrapedDocument(
        source_id=fetch.source_id,
        fetch_id=fetch.fetch_id,
        original_url=fetch.original_url,
        final_url=fetch.final_url,
        document_type=DocumentType.UNKNOWN,
        retrieved_at=fetch.retrieved_at,
        raw_document=fetch.content_reference.model_copy(update={"content_type": None}),
    )

    assert document.content_type is None
    assert document.metadata == ()


def test_scraped_document_rejects_duplicate_metadata_and_overwritten_raw_content() -> None:
    """Metadata names and raw/processed storage identities should remain unambiguous."""
    values = make_document().model_dump()
    values["metadata"] = (
        DocumentMetadata(name="language", value="en"),
        DocumentMetadata(name="language", value="fr"),
    )
    with pytest.raises(ValidationError, match="metadata names"):
        ScrapedDocument.model_validate(values)

    values = make_document().model_dump()
    values["processed_document"] = values["raw_document"]
    with pytest.raises(ValidationError, match="distinct storage keys"):
        ScrapedDocument.model_validate(values)

    values = make_document().model_dump()
    values["content_type"] = "application/json"
    with pytest.raises(ValidationError, match="media types must match"):
        ScrapedDocument.model_validate(values)


@pytest.mark.parametrize(
    ("status", "fetch_results", "documents", "statistics", "errors", "stop_reason"),
    [
        (
            ScrapingStatus.COMPLETED,
            (make_successful_fetch(),),
            (make_document(),),
            make_statistics(),
            (),
            ScrapingStopReason.OBJECTIVE_REACHED,
        ),
        (
            ScrapingStatus.PARTIAL,
            (
                make_successful_fetch(),
                make_failed_fetch(source_id=SECOND_SOURCE_ID, fetch_id=SECOND_FETCH_ID),
            ),
            (make_document(),),
            make_statistics(
                sources_received=2,
                sources_processed=2,
                requests_attempted=2,
                failed_fetches=1,
            ),
            (),
            ScrapingStopReason.BUDGET_EXHAUSTED,
        ),
        (
            ScrapingStatus.NO_DOCUMENTS,
            (make_failed_fetch(status=FetchStatus.SKIPPED),),
            (),
            make_statistics(
                sources_processed=0,
                requests_attempted=0,
                successful_fetches=0,
                skipped_fetches=1,
                skipped_sources=1,
                documents_created=0,
                total_download_bytes=0,
            ),
            (),
            ScrapingStopReason.NO_FETCHABLE_SOURCES,
        ),
        (
            ScrapingStatus.NO_DOCUMENTS,
            (make_successful_fetch(),),
            (),
            make_statistics(documents_created=0),
            (),
            ScrapingStopReason.NO_USABLE_DOCUMENTS,
        ),
        (
            ScrapingStatus.FAILED,
            (make_failed_fetch(),),
            (),
            make_statistics(
                successful_fetches=0,
                failed_fetches=1,
                documents_created=0,
                total_download_bytes=0,
            ),
            (make_error(),),
            ScrapingStopReason.CRITICAL_ERROR,
        ),
        (
            ScrapingStatus.CANCELLED,
            (make_failed_fetch(status=FetchStatus.CANCELLED),),
            (),
            make_statistics(
                requests_attempted=0,
                successful_fetches=0,
                cancelled_fetches=1,
                documents_created=0,
                total_download_bytes=0,
            ),
            (),
            ScrapingStopReason.CANCELLED,
        ),
    ],
)
def test_scraping_result_supports_all_terminal_outcomes(  # noqa: PLR0913, PLR0917
    status: ScrapingStatus,
    fetch_results: tuple[FetchResult, ...],
    documents: tuple[ScrapedDocument, ...],
    statistics: ScrapingStatistics,
    errors: tuple[ScrapingError, ...],
    stop_reason: ScrapingStopReason,
) -> None:
    """Complete, partial, empty, failed, and cancelled missions should be explicit."""
    result = ScrapingResult(
        request_id=REQUEST_ID,
        scraping_id=SCRAPING_ID,
        status=status,
        fetch_results=fetch_results,
        documents=documents,
        statistics=statistics,
        errors=errors,
        stop_reason=stop_reason,
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
    )

    assert result.status is status


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"completed_at": STARTED_AT - timedelta(seconds=1)}, "completed_at"),
        ({"fetch_results": ()}, "unknown fetch_id"),
        ({"statistics": make_statistics(total_download_bytes=0)}, "total_download_bytes"),
        ({"status": ScrapingStatus.FAILED}, "failed scraping"),
    ],
)
def test_scraping_result_rejects_broken_relations_and_statuses(
    changes: dict[str, object], message: str
) -> None:
    """Aggregate results should reconcile their documents, counters, and terminal state."""
    values = {**make_completed_result().model_dump(), **changes}
    with pytest.raises(ValidationError, match=message):
        ScrapingResult.model_validate(values)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"fetch_results": (make_successful_fetch(), make_successful_fetch())},
            "fetch result identifiers must be unique",
        ),
        (
            {"documents": (make_document(), make_document())},
            "scraped document identifiers must be unique",
        ),
        (
            {"documents": (make_document().model_copy(update={"source_id": SECOND_SOURCE_ID}),)},
            "source_id does not match",
        ),
        (
            {
                "documents": (
                    make_document().model_copy(
                        update={"final_url": "https://example.org/redirected"}
                    ),
                )
            },
            "URLs do not match",
        ),
        (
            {
                "documents": (
                    make_document().model_copy(
                        update={"raw_document": make_reference("raw/other.html")}
                    ),
                )
            },
            "raw reference does not match",
        ),
        (
            {
                "documents": (
                    make_document().model_copy(
                        update={"retrieved_at": RETRIEVED_AT + timedelta(seconds=1)}
                    ),
                )
            },
            "retrieval time does not match",
        ),
        (
            {"errors": (make_error(fetch_id=SECOND_FETCH_ID),)},
            "error references an unknown fetch_id",
        ),
        (
            {"errors": (make_error(source_id=SECOND_SOURCE_ID),)},
            "error source_id does not match",
        ),
    ],
)
def test_scraping_result_rejects_uncorrelated_identifiers(
    changes: dict[str, object], message: str
) -> None:
    """Every retained document and operation error should preserve exact provenance."""
    values = {**make_completed_result().model_dump(), **changes}
    with pytest.raises(ValidationError, match=message):
        ScrapingResult.model_validate(values)


def test_scraping_statistics_reject_incoherent_counts() -> None:
    """Standalone statistics should reject impossible source and request totals."""
    with pytest.raises(ValidationError, match="sources_received"):
        make_statistics(sources_received=0)
    with pytest.raises(ValidationError, match="requests_attempted"):
        make_statistics(requests_attempted=2)


def test_scraping_contracts_round_trip_json_and_generate_schema() -> None:
    """Terminal results should remain stable over JSON and publish a complete schema."""
    result = make_completed_result()

    restored = ScrapingResult.model_validate_json(result.model_dump_json())
    schema = ScrapingResult.model_json_schema()

    assert restored == result
    assert "ScrapedDocument" in schema["$defs"]
    assert "FetchResult" in schema["$defs"]
