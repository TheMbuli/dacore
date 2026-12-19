"""Provider-independent contracts for preliminary source evaluation."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import Field, model_validator

from agentic_scraper.models.common import ContractModel, NonEmptyText
from agentic_scraper.models.discovery import Score, SourceAssessment, SourcePriority
from agentic_scraper.models.source_processing import SourceCandidate

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Weight = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
_WEIGHT_SUM_TOLERANCE = 1e-9


class EvaluationCriterion(StrEnum):
    """Independent signals used to prioritize a source."""

    RELEVANCE = "relevance"
    AUTHORITY = "authority"
    FRESHNESS = "freshness"
    COVERAGE = "coverage"
    EXPLOITABILITY = "exploitability"


class EvidenceOrigin(StrEnum):
    """Origin of one preliminary evaluation observation."""

    DETERMINISTIC = "deterministic"
    SEMANTIC = "semantic"


class SemanticEvaluationStatus(StrEnum):
    """Outcome of semantic evaluation for one source."""

    APPLIED = "applied"
    SKIPPED_BUDGET = "skipped_budget"
    FAILED = "failed"


class EvaluationStatus(StrEnum):
    """Aggregate completeness of a source-evaluation operation."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    DETERMINISTIC_ONLY = "deterministic_only"
    NO_SOURCES = "no_sources"


class EvaluationEvidence(ContractModel):
    """One observation supporting a criterion score and its limitations."""

    criterion: EvaluationCriterion
    origin: EvidenceOrigin
    description: NonEmptyText
    limitation: NonEmptyText


class EvaluationWeights(ContractModel):
    """Relative influence of every available criterion on aggregate priority."""

    relevance: Weight = 0.30
    authority: Weight = 0.20
    freshness: Weight = 0.15
    coverage: Weight = 0.20
    exploitability: Weight = 0.15

    @model_validator(mode="after")
    def require_normalized_weights(self) -> "EvaluationWeights":
        """Require a meaningful normalized policy rather than hidden rescaling."""
        total = (
            self.relevance + self.authority + self.freshness + self.coverage + self.exploitability
        )
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            msg = "evaluation weights must sum to 1.0"
            raise ValueError(msg)
        return self


class EvaluationPolicy(ContractModel):
    """Configurable scoring, batching, and bounded model-call policy."""

    weights: EvaluationWeights = Field(default_factory=EvaluationWeights)
    high_priority_threshold: Score = 75.0
    low_priority_threshold: Score = 40.0
    semantic_batch_size: Annotated[int, Field(ge=1, le=50)] = 10
    max_model_calls: Annotated[int, Field(ge=0, le=100)] = 3
    max_validation_attempts: Annotated[int, Field(ge=1, le=5)] = 2

    @model_validator(mode="after")
    def validate_thresholds(self) -> "EvaluationPolicy":
        """Keep priority bands ordered and attainable."""
        if self.low_priority_threshold >= self.high_priority_threshold:
            msg = "low priority threshold must be below high priority threshold"
            raise ValueError(msg)
        return self


class EvaluatedSource(ContractModel):
    """One candidate with preserved provenance and preliminary prioritization."""

    candidate: SourceCandidate
    assessment: SourceAssessment | None
    evidence: tuple[EvaluationEvidence, ...] = ()
    overall_score: Score | None = None
    priority: SourcePriority
    rank: PositiveInt
    semantic_status: SemanticEvaluationStatus

    @model_validator(mode="after")
    def validate_assessment_state(self) -> "EvaluatedSource":
        """Keep aggregate scores and evidence aligned with an actual assessment."""
        if self.assessment is None and (self.overall_score is not None or self.evidence):
            msg = "unassessed sources cannot have an overall score or evidence"
            raise ValueError(msg)
        if self.assessment is not None and self.overall_score is None:
            msg = "assessed sources require an overall score"
            raise ValueError(msg)
        return self


class SourceEvaluationResult(ContractModel):
    """Validated ranked output of preliminary source evaluation."""

    request_id: UUID
    sources: tuple[EvaluatedSource, ...] = ()
    policy: EvaluationPolicy
    status: EvaluationStatus
    source_count: NonNegativeInt
    assessed_count: NonNegativeInt
    semantic_evaluated_count: NonNegativeInt
    model_call_count: NonNegativeInt
    warnings: tuple[NonEmptyText, ...] = ()
    errors: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_result(self) -> "SourceEvaluationResult":
        """Require complete source retention, statistics, ranking, and status consistency."""
        if self.source_count != len(self.sources):
            msg = "source_count must equal the number of ranked sources"
            raise ValueError(msg)
        if self.assessed_count != sum(item.assessment is not None for item in self.sources):
            msg = "assessed_count must equal sources with an assessment"
            raise ValueError(msg)
        if self.semantic_evaluated_count != sum(
            item.semantic_status is SemanticEvaluationStatus.APPLIED for item in self.sources
        ):
            msg = "semantic_evaluated_count must equal sources with applied semantic evaluation"
            raise ValueError(msg)
        if self.model_call_count > self.policy.max_model_calls:
            msg = "model_call_count exceeds the configured budget"
            raise ValueError(msg)
        source_ids = [item.candidate.source_id for item in self.sources]
        if len(source_ids) != len(set(source_ids)):
            msg = "evaluated source identifiers must be unique"
            raise ValueError(msg)
        if tuple(item.rank for item in self.sources) != tuple(range(1, len(self.sources) + 1)):
            msg = "evaluated source ranks must be consecutive from one"
            raise ValueError(msg)
        if not self.sources and self.status is not EvaluationStatus.NO_SOURCES:
            msg = "an empty evaluation must use no_sources status"
            raise ValueError(msg)
        if self.sources and self.status is EvaluationStatus.NO_SOURCES:
            msg = "no_sources status cannot contain sources"
            raise ValueError(msg)
        return self
