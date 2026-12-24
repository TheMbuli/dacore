"""Provider-independent contracts for future scraping operations."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    Field,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)

from agentic_scraper.models.common import ContractModel, NonEmptyText
from agentic_scraper.models.discovery import DiscoveredSource, DiscoverySourceType
from agentic_scraper.models.planning import CollectionConstraints

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
MimeType = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        pattern=r"^[a-z0-9][a-z0-9.+-]{0,126}/[a-z0-9][a-z0-9.+-]{0,126}$",
    ),
]
MetadataValue = str | int | float | bool | None


UNVERIFIED_TYPE = "Declared media type only; content unverified."


class DocumentType(StrEnum):
    """Document formats identified from retrieved content."""

    HTML = "html"
    JSON = "json"
    PDF = "pdf"
    CSV = "csv"
    SPREADSHEET = "spreadsheet"
    PLAIN_TEXT = "plain_text"
    UNKNOWN = "unknown"


class FetchStatus(StrEnum):
    """Terminal outcome of one resource retrieval operation."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class FetchMethod(StrEnum):
    """Provider-neutral category of retrieval mechanism."""

    HTTP = "http"
    BROWSER = "browser"
    CRAWLER = "crawler"
    DOCUMENT_READER = "document_reader"


class ScrapingErrorCode(StrEnum):
    """Stable error categories independent from retrieval libraries."""

    NETWORK_ERROR = "network_error"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    ACCESS_DENIED = "access_denied"
    SECURITY_BLOCKED = "security_blocked"
    ROBOTS_DENIED = "robots_denied"
    RESPONSE_TOO_LARGE = "response_too_large"
    UNSUPPORTED_CONTENT = "unsupported_content"
    INVALID_CONTENT = "invalid_content"
    CANCELLED = "cancelled"
    INTERNAL_ERROR = "internal_error"
    BROWSER_UNAVAILABLE = "browser_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ChecksumAlgorithm(StrEnum):
    """Approved digest algorithms for stored document integrity."""

    SHA256 = "sha256"
    SHA384 = "sha384"
    SHA512 = "sha512"


class ScrapingStatus(StrEnum):
    """Terminal outcome of one scraping mission."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    NO_DOCUMENTS = "no_documents"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ScrapingStopReason(StrEnum):
    """Deterministic reason why a scraping mission terminated."""

    OBJECTIVE_REACHED = "objective_reached"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_FETCHABLE_SOURCES = "no_fetchable_sources"
    NO_USABLE_DOCUMENTS = "no_usable_documents"
    CRITICAL_ERROR = "critical_error"
    CANCELLED = "cancelled"


class SourceScrapingLimits(ContractModel):
    """Optional hard limits applied to one discovered source."""

    source_id: UUID
    max_pages: PositiveInt | None = None
    max_requests: PositiveInt | None = None
    max_download_bytes: PositiveInt | None = None
    max_depth: Annotated[int, Field(ge=0, le=20)] | None = None

    @model_validator(mode="after")
    def require_limit_and_consistent_counts(self) -> "SourceScrapingLimits":
        """Require at least one limit and enough requests for the page limit."""
        if all(
            value is None
            for value in (
                self.max_pages,
                self.max_requests,
                self.max_download_bytes,
                self.max_depth,
            )
        ):
            msg = "source scraping limits require at least one configured limit"
            raise ValueError(msg)
        if (
            self.max_pages is not None
            and self.max_requests is not None
            and self.max_pages > self.max_requests
        ):
            msg = "source max_pages must not exceed source max_requests"
            raise ValueError(msg)
        return self


class ScrapingBudget(ContractModel):
    """System-controlled global and per-source limits for one scraping mission."""

    max_pages: Annotated[int, Field(ge=1, le=100_000)]
    max_requests: Annotated[int, Field(ge=1, le=1_000_000)]
    max_duration_seconds: Annotated[float, Field(gt=0, le=86_400, allow_inf_nan=False)]
    max_total_download_bytes: Annotated[int, Field(ge=1, le=1_000_000_000_000)]
    max_response_bytes: Annotated[int, Field(ge=1, le=10_000_000_000)]
    max_concurrent_requests: Annotated[int, Field(ge=1, le=100)]
    max_depth: Annotated[int, Field(ge=0, le=20)] = 0
    max_retries: Annotated[int, Field(ge=0, le=10)] = 0
    per_source_limits: tuple[SourceScrapingLimits, ...] = ()

    @model_validator(mode="after")
    def validate_limits(self) -> "ScrapingBudget":
        """Keep nested and aggregate limits within the global hard bounds."""
        if self.max_pages > self.max_requests:
            msg = "max_pages must not exceed max_requests"
            raise ValueError(msg)
        if self.max_response_bytes > self.max_total_download_bytes:
            msg = "max_response_bytes must not exceed max_total_download_bytes"
            raise ValueError(msg)
        source_ids = [limits.source_id for limits in self.per_source_limits]
        if len(source_ids) != len(set(source_ids)):
            msg = "per-source scraping limit identifiers must be unique"
            raise ValueError(msg)
        for limits in self.per_source_limits:
            if limits.max_pages is not None and limits.max_pages > self.max_pages:
                msg = "source max_pages must not exceed global max_pages"
                raise ValueError(msg)
            if limits.max_requests is not None and limits.max_requests > self.max_requests:
                msg = "source max_requests must not exceed global max_requests"
                raise ValueError(msg)
            if (
                limits.max_download_bytes is not None
                and limits.max_download_bytes > self.max_total_download_bytes
            ):
                msg = "source max_download_bytes must not exceed the global download limit"
                raise ValueError(msg)
            if limits.max_depth is not None and limits.max_depth > self.max_depth:
                msg = "source max_depth must not exceed global max_depth"
                raise ValueError(msg)
        return self


class ScrapingRequest(ContractModel):
    """Mission submitted to a future scraping engine after source discovery."""

    request_id: UUID
    scraping_id: UUID = Field(default_factory=uuid4)
    sources: Annotated[tuple[DiscoveredSource, ...], Field(min_length=1)]
    budget: ScrapingBudget
    constraints: CollectionConstraints
    created_at: AwareDatetime

    @model_validator(mode="after")
    def validate_mission(self) -> "ScrapingRequest":
        """Correlate selected sources and preserve stricter system limits."""
        source_ids = [source.source_id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            msg = "scraping request source identifiers must be unique"
            raise ValueError(msg)
        if any(source.discovered_at > self.created_at for source in self.sources):
            msg = "created_at must be on or after every source discovery time"
            raise ValueError(msg)
        unknown_limits = {limits.source_id for limits in self.budget.per_source_limits}.difference(
            source_ids
        )
        if unknown_limits:
            msg = "per-source scraping limits reference unknown source identifiers"
            raise ValueError(msg)
        system_max_pages = self.constraints.operational.max_pages
        if system_max_pages is not None and self.budget.max_pages > system_max_pages:
            msg = "scraping budget max_pages exceeds the system operational limit"
            raise ValueError(msg)
        system_max_sources = self.constraints.operational.max_sources
        if system_max_sources is not None and len(self.sources) > system_max_sources:
            msg = "scraping sources exceed the system operational limit"
            raise ValueError(msg)
        return self


class FetchRequest(ContractModel):
    """One bounded request to retrieve a source resource."""

    fetch_id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    source_id: UUID
    url: HttpUrl
    expected_content_type: MimeType | None = None
    expected_document_type: DiscoverySourceType = DiscoverySourceType.UNKNOWN
    timeout_seconds: Annotated[float, Field(gt=0, le=3_600, allow_inf_nan=False)]
    max_response_bytes: Annotated[int, Field(ge=1, le=10_000_000_000)]
    depth: Annotated[int, Field(ge=0, le=20)] = 0
    parent_document_id: UUID | None = None

    @model_validator(mode="after")
    def validate_navigation_provenance(self) -> "FetchRequest":
        """Require a parent exactly for resources reached below the root depth."""
        if self.depth == 0 and self.parent_document_id is not None:
            msg = "root fetch requests must not reference a parent document"
            raise ValueError(msg)
        if self.depth > 0 and self.parent_document_id is None:
            msg = "nested fetch requests require a parent document"
            raise ValueError(msg)
        return self


class DocumentReference(ContractModel):
    """Opaque reference to stored content, never the content itself."""

    storage_key: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1_024)
    ]
    size_bytes: NonNegativeInt
    content_type: MimeType | None = None
    checksum: Annotated[str, StringConstraints(to_lower=True, pattern=r"^[0-9a-f]+$")] | None = None
    checksum_algorithm: ChecksumAlgorithm | None = None

    @field_validator("storage_key")
    @classmethod
    def validate_storage_key(cls, value: str) -> str:
        """Reject absolute paths, traversal components, URLs, and query-bearing keys."""
        parts = value.replace("\\", "/").split("/")
        if (
            value.startswith(("/", "\\"))
            or "://" in value
            or ":" in value
            or "\\" in value
            or "?" in value
            or "#" in value
            or ".." in parts
        ):
            msg = "storage_key must be an opaque relative key without URL or traversal syntax"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_checksum(self) -> "DocumentReference":
        """Require complete checksum metadata and the exact digest length."""
        if (self.checksum is None) != (self.checksum_algorithm is None):
            msg = "checksum and checksum_algorithm must be provided together"
            raise ValueError(msg)
        if self.checksum is not None and self.checksum_algorithm is not None:
            expected_lengths = {
                ChecksumAlgorithm.SHA256: 64,
                ChecksumAlgorithm.SHA384: 96,
                ChecksumAlgorithm.SHA512: 128,
            }
            if len(self.checksum) != expected_lengths[self.checksum_algorithm]:
                msg = "checksum length does not match checksum_algorithm"
                raise ValueError(msg)
        return self


class ScrapingError(ContractModel):
    """Sanitized failure associated with a source or fetch operation."""

    error_code: ScrapingErrorCode
    message: NonEmptyText
    source_id: UUID
    fetch_id: UUID | None = None
    retryable: bool
    occurred_at: AwareDatetime


class FetchResult(ContractModel):
    """Technical result of one provider-neutral resource retrieval."""

    fetch_id: UUID
    source_id: UUID
    original_url: HttpUrl
    initial_content_reference: DocumentReference | None = None
    declared_charset: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None
    ) = None
    redirect_chain: tuple[HttpUrl, ...] = ()
    final_url: HttpUrl | None = None
    status: FetchStatus
    http_status: Annotated[int, Field(ge=100, le=599)] | None = None
    content_type: MimeType | None = None
    size_bytes: NonNegativeInt | None = None
    duration_ms: NonNegativeInt
    fetch_method: FetchMethod | None = None
    retrieved_at: AwareDatetime
    content_reference: DocumentReference | None = None
    error: ScrapingError | None = None
    warnings: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_outcome(self) -> "FetchResult":
        """Align terminal status, stored content, errors, and correlation identifiers."""
        if self.initial_content_reference is not None and (
            self.status != FetchStatus.SUCCEEDED
            or self.fetch_method != FetchMethod.BROWSER
            or self.content_reference is None
            or self.content_reference.storage_key == self.initial_content_reference.storage_key
        ):
            msg = "initial content requires separate successful browser output"
            raise ValueError(msg)
        if self.status is FetchStatus.SUCCEEDED:
            self._validate_success()
        else:
            self._validate_non_success()
        if self.error is not None:
            self._validate_error_correlation()
        return self

    def _validate_success(self) -> None:
        """Validate fields that represent stored successful content."""
        if self.final_url is None or self.content_reference is None:
            msg = "successful fetches require a final URL and content reference"
            raise ValueError(msg)
        if self.fetch_method is None:
            msg = "successful fetches require a fetch method"
            raise ValueError(msg)
        if self.error is not None:
            msg = "successful fetches must not contain an error"
            raise ValueError(msg)
        if self.size_bytes != self.content_reference.size_bytes:
            msg = "successful fetch size must match its content reference"
            raise ValueError(msg)
        if (
            self.content_type is not None
            and self.content_reference.content_type is not None
            and self.content_type != self.content_reference.content_type
        ):
            msg = "fetch and content-reference media types must match"
            raise ValueError(msg)

    def _validate_non_success(self) -> None:
        """Validate fields that represent failed, skipped, or cancelled work."""
        if self.error is None:
            msg = "non-successful fetches require an error"
            raise ValueError(msg)
        if self.content_reference is not None:
            msg = "non-successful fetches must not expose a content reference"
            raise ValueError(msg)
        if self.status is FetchStatus.SKIPPED and self.fetch_method is not None:
            msg = "skipped fetches must not report a fetch method"
            raise ValueError(msg)

    def _validate_error_correlation(self) -> None:
        """Correlate one sanitized error with this exact operation."""
        if self.error is None:  # pragma: no cover - guarded by caller
            return
        if self.error.fetch_id != self.fetch_id:
            msg = "fetch error fetch_id does not match its result"
            raise ValueError(msg)
        if self.error.source_id != self.source_id:
            msg = "fetch error source_id does not match its result"
            raise ValueError(msg)
        if self.error.occurred_at > self.retrieved_at:
            msg = "fetch error must occur on or before result retrieval time"
            raise ValueError(msg)


class DocumentMetadata(ContractModel):
    """One immutable scalar metadata item extracted during technical preparation."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_.-]{0,127}$")]
    value: MetadataValue


class ScrapedDocument(ContractModel):
    """Retrieved document prepared for a future extraction agent."""

    document_id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    fetch_id: UUID
    original_url: HttpUrl
    final_url: HttpUrl
    content_type: MimeType | None = None
    document_type: DocumentType = DocumentType.UNKNOWN
    retrieved_at: AwareDatetime
    raw_document: DocumentReference
    processed_document: DocumentReference | None = None
    metadata: tuple[DocumentMetadata, ...] = ()
    warnings: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_document(self) -> "ScrapedDocument":
        """Retain raw provenance and reject ambiguous prepared-document metadata."""
        if (
            self.content_type is not None
            and self.raw_document.content_type is not None
            and self.content_type != self.raw_document.content_type
        ):
            msg = "document and raw-reference media types must match"
            raise ValueError(msg)
        if (
            self.processed_document is not None
            and self.processed_document.storage_key == self.raw_document.storage_key
        ):
            msg = "processed and raw documents must use distinct storage keys"
            raise ValueError(msg)
        names = [item.name for item in self.metadata]
        if len(names) != len(set(names)):
            msg = "document metadata names must be unique"
            raise ValueError(msg)
        return self


class ScrapingStatistics(ContractModel):
    """Measured resource consumption for one scraping mission."""

    sources_received: NonNegativeInt
    sources_processed: NonNegativeInt
    requests_attempted: NonNegativeInt
    successful_fetches: NonNegativeInt
    failed_fetches: NonNegativeInt
    skipped_fetches: NonNegativeInt = 0
    cancelled_fetches: NonNegativeInt = 0
    skipped_sources: NonNegativeInt
    documents_created: NonNegativeInt
    total_download_bytes: NonNegativeInt
    duration_ms: NonNegativeInt

    @model_validator(mode="after")
    def validate_counts(self) -> "ScrapingStatistics":
        """Enforce count relationships that do not require execution details."""
        if self.sources_processed + self.skipped_sources > self.sources_received:
            msg = "processed and skipped sources must not exceed sources_received"
            raise ValueError(msg)
        if self.requests_attempted != self.successful_fetches + self.failed_fetches:
            msg = "requests_attempted must equal successful and failed fetches"
            raise ValueError(msg)
        return self


class ScrapingResult(ContractModel):
    """Validated terminal result consumed by a future extraction agent."""

    request_id: UUID
    scraping_id: UUID
    status: ScrapingStatus
    fetch_results: tuple[FetchResult, ...] = ()
    documents: tuple[ScrapedDocument, ...] = ()
    statistics: ScrapingStatistics
    errors: tuple[ScrapingError, ...] = ()
    warnings: tuple[NonEmptyText, ...] = ()
    stop_reason: ScrapingStopReason
    started_at: AwareDatetime
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_result(self) -> "ScrapingResult":
        """Enforce chronology, provenance, measured statistics, and terminal semantics."""
        if self.completed_at < self.started_at:
            msg = "completed_at must be on or after started_at"
            raise ValueError(msg)
        self._validate_identifiers()
        results = {result.fetch_id: result for result in self.fetch_results}
        self._validate_documents(results)
        self._validate_errors(results)
        self._validate_statistics()
        self._validate_status()
        return self

    def _validate_identifiers(self) -> None:
        """Require unique fetch and document identifiers."""
        fetch_ids = [result.fetch_id for result in self.fetch_results]
        document_ids = [document.document_id for document in self.documents]
        if len(fetch_ids) != len(set(fetch_ids)):
            msg = "fetch result identifiers must be unique"
            raise ValueError(msg)
        if len(document_ids) != len(set(document_ids)):
            msg = "scraped document identifiers must be unique"
            raise ValueError(msg)

    def _validate_documents(self, results: dict[UUID, FetchResult]) -> None:
        """Correlate every document with its successful fetch result."""
        for document in self.documents:
            result = results.get(document.fetch_id)
            if result is None:
                msg = "scraped document references an unknown fetch_id"
                raise ValueError(msg)
            if result.status is not FetchStatus.SUCCEEDED:
                msg = "scraped documents must reference successful fetches"
                raise ValueError(msg)
            if result.source_id != document.source_id:
                msg = "scraped document source_id does not match its fetch result"
                raise ValueError(msg)
            if (
                result.original_url != document.original_url
                or result.final_url != document.final_url
            ):
                msg = "scraped document URLs do not match its fetch result"
                raise ValueError(msg)
            if (
                result.initial_content_reference
                and document.raw_document == result.initial_content_reference
                and document.processed_document != result.content_reference
            ):
                msg = "rendered reference does not match fetched snapshot"
                raise ValueError(msg)
            if document.raw_document not in (
                result.content_reference,
                result.initial_content_reference,
            ):
                msg = "scraped document raw reference does not match fetched content"
                raise ValueError(msg)
            if result.retrieved_at != document.retrieved_at:
                msg = "scraped document retrieval time does not match its fetch result"
                raise ValueError(msg)

    def _validate_errors(self, results: dict[UUID, FetchResult]) -> None:
        """Correlate aggregate errors that identify a fetch operation."""
        for error in self.errors:
            if error.fetch_id is None:
                continue
            result = results.get(error.fetch_id)
            if result is None:
                msg = "scraping error references an unknown fetch_id"
                raise ValueError(msg)
            if result.source_id != error.source_id:
                msg = "scraping error source_id does not match its fetch result"
                raise ValueError(msg)

    def _validate_statistics(self) -> None:
        """Reconcile reported counters with the retained technical results."""
        status_counts = {
            status: sum(result.status is status for result in self.fetch_results)
            for status in FetchStatus
        }
        processed_sources = {
            result.source_id
            for result in self.fetch_results
            if result.status is not FetchStatus.SKIPPED
        }
        skipped_sources = {
            result.source_id
            for result in self.fetch_results
            if all(
                candidate.status is FetchStatus.SKIPPED
                for candidate in self.fetch_results
                if candidate.source_id == result.source_id
            )
        }
        expected = {
            "sources_processed": len(processed_sources),
            "requests_attempted": (
                status_counts[FetchStatus.SUCCEEDED] + status_counts[FetchStatus.FAILED]
            ),
            "successful_fetches": status_counts[FetchStatus.SUCCEEDED],
            "failed_fetches": status_counts[FetchStatus.FAILED],
            "skipped_fetches": status_counts[FetchStatus.SKIPPED],
            "cancelled_fetches": status_counts[FetchStatus.CANCELLED],
            "skipped_sources": len(skipped_sources),
            "documents_created": len(self.documents),
            "total_download_bytes": sum(result.size_bytes or 0 for result in self.fetch_results),
        }
        for field_name, expected_value in expected.items():
            if getattr(self.statistics, field_name) != expected_value:
                msg = f"{field_name} does not match retained scraping results"
                raise ValueError(msg)

    def _validate_status(self) -> None:
        """Keep each terminal status aligned with documents, failures, and stop reason."""
        statuses = {result.status for result in self.fetch_results}
        if self.status is ScrapingStatus.COMPLETED:
            valid = (
                bool(self.documents)
                and statuses == {FetchStatus.SUCCEEDED}
                and not self.errors
                and self.stop_reason is ScrapingStopReason.OBJECTIVE_REACHED
            )
            message = "completed scraping requires only successful fetches and documents"
        elif self.status is ScrapingStatus.PARTIAL:
            valid = (
                bool(self.documents)
                and bool(statuses.difference({FetchStatus.SUCCEEDED}))
                and self.stop_reason
                in {ScrapingStopReason.OBJECTIVE_REACHED, ScrapingStopReason.BUDGET_EXHAUSTED}
            )
            message = "partial scraping requires documents and an incomplete fetch outcome"
        elif self.status is ScrapingStatus.NO_DOCUMENTS:
            valid = (
                not self.documents
                and FetchStatus.FAILED not in statuses
                and FetchStatus.CANCELLED not in statuses
                and self.stop_reason
                in {
                    ScrapingStopReason.NO_FETCHABLE_SOURCES,
                    ScrapingStopReason.NO_USABLE_DOCUMENTS,
                    ScrapingStopReason.BUDGET_EXHAUSTED,
                }
            )
            message = "no-documents scraping cannot contain failed or cancelled fetches"
        elif self.status is ScrapingStatus.FAILED:
            valid = (
                not self.documents
                and (FetchStatus.FAILED in statuses or bool(self.errors))
                and self.stop_reason is ScrapingStopReason.CRITICAL_ERROR
            )
            message = "failed scraping requires an error and no documents"
        else:
            valid = (
                FetchStatus.CANCELLED in statuses
                and self.stop_reason is ScrapingStopReason.CANCELLED
            )
            message = "cancelled scraping requires a cancelled fetch outcome"
        if not valid:
            raise ValueError(message)
