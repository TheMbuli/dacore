"""Provider-independent contracts for discovering collection sources."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, HttpUrl, model_validator

from agentic_scraper.models.common import (
    ContractModel,
    DomainName,
    LanguageCode,
    NonEmptyText,
    PositiveInt,
)

Score = Annotated[float, Field(ge=0.0, le=100.0, allow_inf_nan=False)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class DiscoverySourceType(StrEnum):
    """Technical formats a future collection engine can consume."""

    HTML_PAGE = "html_page"
    API = "api"
    PDF_DOCUMENT = "pdf_document"
    CSV_FILE = "csv_file"
    JSON_FILE = "json_file"
    SPREADSHEET = "spreadsheet"
    UNKNOWN = "unknown"


class SourcePriority(StrEnum):
    """Relative scheduling priority for future source collection."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class DiscoveryStatus(StrEnum):
    """Terminal outcomes of a source discovery operation."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    NO_RESULTS = "no_results"
    FAILED = "failed"


class DiscoveryStopReason(StrEnum):
    """Deterministic reason why a discovery run terminated."""

    OBJECTIVE_REACHED = "objective_reached"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_PROGRESS = "no_progress"
    NO_PENDING_QUERIES = "no_pending_queries"
    CRITICAL_ERROR = "critical_error"


class DiscoveryAction(StrEnum):
    """Next transition selected by the discovery decision engine."""

    CONTINUE = "continue"
    REFORMULATE = "reformulate"
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAIL = "fail"


class DiscoveryBudget(ContractModel):
    """Hard operational limits for one bounded discovery run."""

    max_iterations: Annotated[int, Field(ge=1, le=100)] = 5
    max_queries: Annotated[int, Field(ge=1, le=1_000)] = 10
    max_provider_calls: Annotated[int, Field(ge=1, le=1_000)] = 10
    max_candidates: Annotated[int, Field(ge=1, le=10_000)] = 100
    max_evaluations: Annotated[int, Field(ge=0, le=10_000)] = 100
    max_reformulations: Annotated[int, Field(ge=0, le=100)] = 2
    max_duration_seconds: Annotated[float, Field(gt=0, le=86_400)] = 300.0
    max_stagnant_iterations: Annotated[int, Field(ge=1, le=100)] = 2
    results_per_query: Annotated[int, Field(ge=1, le=20)] = 10
    target_sources: Annotated[int, Field(ge=1, le=10_000)] = 10


class DiscoveryStatistics(ContractModel):
    """Exact logical resource consumption recorded by the orchestrator."""

    iterations: NonNegativeInt = 0
    queries_executed: NonNegativeInt = 0
    provider_calls: NonNegativeInt = 0
    search_results_received: NonNegativeInt = 0
    candidates_processed: NonNegativeInt = 0
    duplicates_merged: NonNegativeInt = 0
    sources_evaluated: NonNegativeInt = 0
    model_evaluation_calls: NonNegativeInt = 0
    reformulations: NonNegativeInt = 0
    stagnant_iterations: NonNegativeInt = 0


class DiscoveryProgress(ContractModel):
    """Measurable state used by deterministic discovery routing."""

    unique_sources: NonNegativeInt
    relevant_sources: NonNegativeInt
    pending_queries: NonNegativeInt
    coverage_gaps: tuple[NonEmptyText, ...] = ()
    new_sources_in_iteration: NonNegativeInt = 0


class DiscoveryDecision(ContractModel):
    """Validated decision produced without delegating limits to a model."""

    action: DiscoveryAction
    reason: NonEmptyText
    stop_reason: DiscoveryStopReason | None = None

    @model_validator(mode="after")
    def validate_terminal_reason(self) -> "DiscoveryDecision":
        """Require stop reasons exactly for terminal decisions."""
        terminal = self.action in {
            DiscoveryAction.COMPLETE,
            DiscoveryAction.PARTIAL,
            DiscoveryAction.FAIL,
        }
        if terminal != (self.stop_reason is not None):
            msg = "terminal discovery decisions require a stop reason"
            raise ValueError(msg)
        return self


class ReformulatedQuery(ContractModel):
    """One model-proposed query whose plan constraints remain system-controlled."""

    query: NonEmptyText
    language: LanguageCode | None = None
    rationale: NonEmptyText


class QueryReformulationResult(ContractModel):
    """Bounded structured result returned by query reformulation."""

    queries: Annotated[tuple[ReformulatedQuery, ...], Field(max_length=20)] = ()
    identified_gaps: tuple[NonEmptyText, ...] = ()
    summary: NonEmptyText


class QueryOrigin(StrEnum):
    """Origin of a managed logical search query."""

    PLAN = "plan"
    REFORMULATION = "reformulation"


class SearchQuery(ContractModel):
    """Provider-neutral query submitted to a future search adapter."""

    query_id: UUID = Field(default_factory=uuid4)
    query: NonEmptyText
    language: LanguageCode | None = None
    geographic_scope: tuple[NonEmptyText, ...] = ()
    preferred_domains: tuple[DomainName, ...] = ()
    excluded_domains: tuple[DomainName, ...] = ()
    max_results: PositiveInt

    @model_validator(mode="after")
    def validate_domains(self) -> "SearchQuery":
        """Reject duplicate or contradictory domain filters."""
        preferred = set(self.preferred_domains)
        excluded = set(self.excluded_domains)
        if len(preferred) != len(self.preferred_domains):
            msg = "preferred_domains must not contain duplicates"
            raise ValueError(msg)
        if len(excluded) != len(self.excluded_domains):
            msg = "excluded_domains must not contain duplicates"
            raise ValueError(msg)
        overlap = preferred.intersection(excluded)
        if overlap:
            domains = ", ".join(sorted(overlap))
            msg = f"domains cannot be both preferred and excluded: {domains}"
            raise ValueError(msg)
        return self


class ManagedSearchQuery(ContractModel):
    """A search query with immutable orchestration provenance."""

    query: SearchQuery
    origin: QueryOrigin
    rationale: NonEmptyText
    parent_query_ids: tuple[UUID, ...] = ()


class SearchResult(ContractModel):
    """Normalized result returned by any search provider adapter."""

    result_id: UUID = Field(default_factory=uuid4)
    query_id: UUID
    title: NonEmptyText
    url: HttpUrl
    description: NonEmptyText | None = None
    rank: PositiveInt
    provider: NonEmptyText
    published_at: AwareDatetime | None = None
    retrieved_at: AwareDatetime

    @model_validator(mode="after")
    def validate_timestamps(self) -> "SearchResult":
        """Reject publication dates later than result retrieval."""
        if self.published_at is not None and self.published_at > self.retrieved_at:
            msg = "published_at must be on or before retrieved_at"
            raise ValueError(msg)
        return self


class SourceAssessment(ContractModel):
    """Preliminary source quality using available independent scores from 0 to 100."""

    relevance_score: Score | None = None
    authority_score: Score | None = None
    freshness_score: Score | None = None
    coverage_score: Score | None = None
    exploitability_score: Score | None = None
    assessment_reason: NonEmptyText
    warnings: tuple[NonEmptyText, ...] = ()
    assessed_at: AwareDatetime

    @model_validator(mode="after")
    def require_available_score(self) -> "SourceAssessment":
        """Distinguish an assessment with evidence from a wholly unassessed source."""
        if all(
            score is None
            for score in (
                self.relevance_score,
                self.authority_score,
                self.freshness_score,
                self.coverage_score,
                self.exploitability_score,
            )
        ):
            msg = "a source assessment requires at least one available criterion score"
            raise ValueError(msg)
        return self


class DiscoveredSource(ContractModel):
    """Selected source with references to every result that revealed it."""

    source_id: UUID = Field(default_factory=uuid4)
    url: HttpUrl
    canonical_url: HttpUrl | None = None
    title: NonEmptyText | None = None
    description: NonEmptyText | None = None
    source_type: DiscoverySourceType = DiscoverySourceType.UNKNOWN
    discovery_queries: Annotated[tuple[UUID, ...], Field(min_length=1)]
    search_result_ids: Annotated[tuple[UUID, ...], Field(min_length=1)]
    assessment: SourceAssessment | None = None
    priority: SourcePriority = SourcePriority.NORMAL
    discovered_at: AwareDatetime

    @model_validator(mode="after")
    def validate_provenance_identifiers(self) -> "DiscoveredSource":
        """Prevent duplicate provenance references on one source."""
        if len(self.discovery_queries) != len(set(self.discovery_queries)):
            msg = "discovery_queries must not contain duplicates"
            raise ValueError(msg)
        if len(self.search_result_ids) != len(set(self.search_result_ids)):
            msg = "search_result_ids must not contain duplicates"
            raise ValueError(msg)
        if self.assessment is not None and self.assessment.assessed_at < self.discovered_at:
            msg = "assessed_at must be on or after discovered_at"
            raise ValueError(msg)
        return self


class DiscoveryResult(ContractModel):
    """Validated terminal output of source discovery for one collection request."""

    request_id: UUID
    sources: tuple[DiscoveredSource, ...] = ()
    executed_queries: tuple[SearchQuery, ...] = ()
    search_results: tuple[SearchResult, ...] = ()
    status: DiscoveryStatus
    warnings: tuple[NonEmptyText, ...] = ()
    errors: tuple[NonEmptyText, ...] = ()
    started_at: AwareDatetime
    completed_at: AwareDatetime
    stop_reason: DiscoveryStopReason | None = None
    statistics: DiscoveryStatistics = Field(default_factory=DiscoveryStatistics)
    limitations: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_result(self) -> "DiscoveryResult":
        """Enforce identifier, provenance, chronology, and status consistency."""
        if self.completed_at < self.started_at:
            msg = "completed_at must be on or after started_at"
            raise ValueError(msg)

        query_ids = tuple(query.query_id for query in self.executed_queries)
        result_ids = tuple(result.result_id for result in self.search_results)
        source_ids = tuple(source.source_id for source in self.sources)
        self._require_unique(query_ids, "query identifiers")
        self._require_unique(result_ids, "result identifiers")
        self._require_unique(source_ids, "source identifiers")
        queries = {query.query_id: query for query in self.executed_queries}
        results = {result.result_id: result for result in self.search_results}

        for result in self.search_results:
            if result.query_id not in queries:
                msg = f"search result references unknown query_id: {result.query_id}"
                raise ValueError(msg)

        canonical_locations: set[str] = set()
        for source in self.sources:
            location = str(source.canonical_url or source.url)
            if location in canonical_locations:
                msg = f"sources must have unique canonical locations: {location}"
                raise ValueError(msg)
            canonical_locations.add(location)
            unknown_queries = set(source.discovery_queries).difference(queries)
            if unknown_queries:
                msg = "source discovery_queries reference unknown query identifiers"
                raise ValueError(msg)
            unknown_results = set(source.search_result_ids).difference(results)
            if unknown_results:
                msg = "source search_result_ids reference unknown result identifiers"
                raise ValueError(msg)
            result_query_ids = {
                results[result_id].query_id for result_id in source.search_result_ids
            }
            if not result_query_ids.issubset(source.discovery_queries):
                msg = "source result provenance is missing its discovery query"
                raise ValueError(msg)

        self._validate_status()
        return self

    @staticmethod
    def _require_unique(values: tuple[UUID, ...], label: str) -> None:
        """Reject duplicate identifiers in one discovery result."""
        if len(set(values)) != len(values):
            msg = f"{label} must be unique"
            raise ValueError(msg)

    def _validate_status(self) -> None:
        """Ensure each terminal status agrees with available sources and errors."""
        if self.status is DiscoveryStatus.COMPLETED and (not self.sources or self.errors):
            msg = "completed discovery requires sources and no errors"
            raise ValueError(msg)
        if self.status is DiscoveryStatus.PARTIAL and (not self.sources or not self.errors):
            msg = "partial discovery requires sources and errors"
            raise ValueError(msg)
        if self.status is DiscoveryStatus.NO_RESULTS and (self.sources or self.errors):
            msg = "no-results discovery requires no sources and no errors"
            raise ValueError(msg)
        if self.status is DiscoveryStatus.NO_RESULTS and not self.executed_queries:
            msg = "no-results discovery requires at least one executed query"
            raise ValueError(msg)
        if self.status is DiscoveryStatus.FAILED and (self.sources or not self.errors):
            msg = "failed discovery requires no sources and at least one error"
            raise ValueError(msg)
