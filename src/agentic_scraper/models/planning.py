"""Provider-independent contracts for dataset collection planning."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import Field, StringConstraints, model_validator

from agentic_scraper.models.common import (
    ContractModel,
    DomainName,
    NonEmptyText,
    NonEmptyTextList,
    PositiveInt,
)


class DataType(StrEnum):
    """Supported logical types for dataset fields."""

    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    URL = "url"
    LIST = "list"


class SourceType(StrEnum):
    """Broad source categories useful during discovery."""

    OFFICIAL = "official"
    GOVERNMENT = "government"
    COMPANY = "company"
    ACADEMIC = "academic"
    NEWS = "news"
    DIRECTORY = "directory"
    OPEN_DATA = "open_data"


class FieldDefinition(ContractModel):
    """Definition of one expected dataset field."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
    description: NonEmptyText
    data_type: DataType
    required: bool
    nullable: bool
    unit: NonEmptyText | None = None


class DatasetSchema(ContractModel):
    """Expected structure of the dataset produced by collection."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
    description: NonEmptyText
    entity_type: NonEmptyText
    fields: Annotated[tuple[FieldDefinition, ...], Field(min_length=1)]
    unique_keys: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_field_references(self) -> "DatasetSchema":
        """Require unique fields and resolvable unique-key references."""
        field_names = [field.name for field in self.fields]
        normalized_names = [name.casefold() for name in field_names]
        if len(normalized_names) != len(set(normalized_names)):
            msg = "field names must be unique"
            raise ValueError(msg)
        if len(self.unique_keys) != len(set(self.unique_keys)):
            msg = "unique keys must not contain duplicates"
            raise ValueError(msg)
        unknown_keys = set(self.unique_keys).difference(field_names)
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            msg = f"unique keys reference unknown fields: {unknown}"
            raise ValueError(msg)
        return self


class TemporalScope(ContractModel):
    """Optional inclusive date interval for source discovery or records."""

    start_date: date | None = None
    end_date: date | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> "TemporalScope":
        """Require a meaningful and chronologically ordered interval."""
        if self.start_date is None and self.end_date is None:
            msg = "at least one temporal boundary is required"
            raise ValueError(msg)
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.start_date > self.end_date
        ):
            msg = "start_date must be on or before end_date"
            raise ValueError(msg)
        return self


class SearchStrategy(ContractModel):
    """Instructions for discovering candidate sources without fetching them."""

    queries: NonEmptyTextList
    preferred_source_types: tuple[SourceType, ...] = ()
    preferred_domains: tuple[NonEmptyText, ...] = ()
    geographic_scope: tuple[NonEmptyText, ...] = ()
    temporal_scope: TemporalScope | None = None
    languages: tuple[NonEmptyText, ...] = ()


class UserCollectionConstraints(ContractModel):
    """Functional collection constraints explicitly requested by the user."""

    target_records: PositiveInt | None = None
    inclusion_criteria: tuple[NonEmptyText, ...] = ()
    exclusion_criteria: tuple[NonEmptyText, ...] = ()
    required_domains: tuple[DomainName, ...] = ()
    excluded_domains: tuple[DomainName, ...] = ()

    @model_validator(mode="after")
    def validate_domain_constraints(self) -> "UserCollectionConstraints":
        """Require unique, non-contradictory mandatory domain constraints."""
        required = set(self.required_domains)
        excluded = set(self.excluded_domains)
        if len(required) != len(self.required_domains):
            msg = "required_domains must not contain duplicates"
            raise ValueError(msg)
        if len(excluded) != len(self.excluded_domains):
            msg = "excluded_domains must not contain duplicates"
            raise ValueError(msg)
        overlap = required.intersection(excluded)
        if overlap:
            domains = ", ".join(sorted(overlap))
            msg = f"domains cannot be both required and excluded: {domains}"
            raise ValueError(msg)
        return self


class OperationalLimits(ContractModel):
    """System-imposed resource limits, distinct from user requirements."""

    max_sources: PositiveInt | None = None
    max_pages: PositiveInt | None = None


class CollectionConstraints(ContractModel):
    """Functional constraints and operational safety limits for collection."""

    user: UserCollectionConstraints
    operational: OperationalLimits


class CollectionPlan(ContractModel):
    """Validated plan consumed by future discovery and extraction agents."""

    request_id: UUID
    objective: NonEmptyText
    dataset_schema: DatasetSchema
    search_strategy: SearchStrategy
    collection_constraints: CollectionConstraints
    assumptions: tuple[NonEmptyText, ...] = ()
    quality_requirements: NonEmptyTextList


class ClarificationRequest(ContractModel):
    """Questions required before a trustworthy collection plan can be created."""

    clarification_id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    questions: NonEmptyTextList
    missing_information: NonEmptyTextList
    reason: NonEmptyText


class ClarificationAnswer(ContractModel):
    """A human answer associated with the exact question that prompted it."""

    question: NonEmptyText
    answer: NonEmptyText


class ClarificationResponse(ContractModel):
    """Typed response used to answer or cancel a pending clarification."""

    action: Literal["answer", "cancel"]
    clarification_id: UUID
    request_id: UUID
    answers: tuple[ClarificationAnswer, ...] = ()

    @model_validator(mode="after")
    def validate_action_and_answers(self) -> "ClarificationResponse":
        """Require answers only for an answer action and prevent duplicate questions."""
        if self.action == "answer" and not self.answers:
            msg = "at least one answer is required"
            raise ValueError(msg)
        if self.action == "cancel" and self.answers:
            msg = "a cancellation must not contain answers"
            raise ValueError(msg)
        questions = [answer.question for answer in self.answers]
        if len(questions) != len(set(questions)):
            msg = "each clarification question may be answered only once"
            raise ValueError(msg)
        return self


class ClarificationExchange(ContractModel):
    """One completed clarification cycle retained as planning context."""

    request: ClarificationRequest
    response: ClarificationResponse

    @model_validator(mode="after")
    def validate_identifiers(self) -> "ClarificationExchange":
        """Require an answered response correlated with its clarification request."""
        if self.response.action != "answer":
            msg = "clarification history may contain answered exchanges only"
            raise ValueError(msg)
        if self.response.request_id != self.request.request_id:
            msg = "clarification response request_id does not match its request"
            raise ValueError(msg)
        if self.response.clarification_id != self.request.clarification_id:
            msg = "clarification response clarification_id does not match its request"
            raise ValueError(msg)
        return self


class PlanReady(ContractModel):
    """Successful planning result."""

    status: Literal["plan_ready"]
    plan: CollectionPlan


class ClarificationRequired(ContractModel):
    """Planning result that requires more user information."""

    status: Literal["clarification_required"]
    clarification: ClarificationRequest


type PlanningResult = Annotated[
    PlanReady | ClarificationRequired,
    Field(discriminator="status"),
]


class PlanningTerminated(ContractModel):
    """Deterministic terminal result when planning cannot continue."""

    status: Literal["planning_terminated"]
    request_id: UUID
    reason: Literal["clarification_limit_reached", "cancelled"]
    message: NonEmptyText
    clarification_history: tuple[ClarificationExchange, ...] = ()


type PlanningOutcome = Annotated[
    PlanReady | ClarificationRequired | PlanningTerminated,
    Field(discriminator="status"),
]
