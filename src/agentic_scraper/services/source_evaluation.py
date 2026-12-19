"""Hybrid deterministic and semantic preliminary source evaluation."""

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import cast
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import TypeAdapter, ValidationError, model_validator

from agentic_scraper.agents.prompts import SOURCE_EVALUATION_SYSTEM_PROMPT
from agentic_scraper.interfaces.structured_output import ModelProviderError, StructuredOutputModel
from agentic_scraper.models.common import ContractModel, NonEmptyText
from agentic_scraper.models.discovery import (
    DiscoverySourceType,
    Score,
    SourceAssessment,
    SourcePriority,
)
from agentic_scraper.models.planning import CollectionPlan, TemporalScope
from agentic_scraper.models.source_evaluation import (
    EvaluatedSource,
    EvaluationCriterion,
    EvaluationEvidence,
    EvaluationPolicy,
    EvaluationStatus,
    EvidenceOrigin,
    SemanticEvaluationStatus,
    SourceEvaluationResult,
)
from agentic_scraper.models.source_processing import (
    SourceCandidate,
    SourceProcessingResult,
    SourceTypeStatus,
)

_LOGGER = logging.getLogger(__name__)
_SCORE_FIELDS = {
    EvaluationCriterion.RELEVANCE: "relevance_score",
    EvaluationCriterion.AUTHORITY: "authority_score",
    EvaluationCriterion.FRESHNESS: "freshness_score",
    EvaluationCriterion.COVERAGE: "coverage_score",
    EvaluationCriterion.EXPLOITABILITY: "exploitability_score",
}
_STRUCTURED_EXPLOITABILITY = {
    DiscoverySourceType.API: 90.0,
    DiscoverySourceType.CSV_FILE: 90.0,
    DiscoverySourceType.JSON_FILE: 90.0,
    DiscoverySourceType.SPREADSHEET: 85.0,
    DiscoverySourceType.HTML_PAGE: 65.0,
    DiscoverySourceType.PDF_DOCUMENT: 45.0,
}


class _SemanticSourceAssessment(ContractModel):
    """Validated semantic signals for one correlated candidate."""

    source_id: UUID
    relevance_score: Score | None = None
    relevance_reason: NonEmptyText | None = None
    coverage_score: Score | None = None
    coverage_reason: NonEmptyText | None = None
    exploitability_score: Score | None = None
    exploitability_reason: NonEmptyText | None = None
    limitations: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_reasons(self) -> "_SemanticSourceAssessment":
        """Require explanations exactly where the model claims a score."""
        pairs = (
            (self.relevance_score, self.relevance_reason, "relevance"),
            (self.coverage_score, self.coverage_reason, "coverage"),
            (self.exploitability_score, self.exploitability_reason, "exploitability"),
        )
        for score, reason, label in pairs:
            if (score is None) != (reason is None):
                msg = f"{label} score and reason must either both be available or both be null"
                raise ValueError(msg)
        if all(score is None for score, _, _ in pairs):
            msg = "semantic assessment requires at least one available score"
            raise ValueError(msg)
        return self


class _SemanticBatchResult(ContractModel):
    """Structured model response for a bounded candidate batch."""

    assessments: tuple[_SemanticSourceAssessment, ...]

    @model_validator(mode="after")
    def require_unique_sources(self) -> "_SemanticBatchResult":
        """Prevent ambiguous duplicate semantic results."""
        identifiers = [assessment.source_id for assessment in self.assessments]
        if len(identifiers) != len(set(identifiers)):
            msg = "semantic source identifiers must be unique"
            raise ValueError(msg)
        return self


_SEMANTIC_RESULT_ADAPTER = TypeAdapter(_SemanticBatchResult)


class _CriterionState:
    """Mutable local accumulator that never escapes the evaluation service."""

    def __init__(self) -> None:
        self.scores: dict[EvaluationCriterion, float] = {}
        self.evidence: list[EvaluationEvidence] = []

    def add(
        self,
        criterion: EvaluationCriterion,
        score: float,
        *,
        origin: EvidenceOrigin,
        description: str,
        limitation: str,
    ) -> None:
        """Set one criterion and retain its supporting observation."""
        self.scores[criterion] = score
        self.evidence.append(
            EvaluationEvidence(
                criterion=criterion,
                origin=origin,
                description=description,
                limitation=limitation,
            )
        )


@dataclass(frozen=True, slots=True)
class _BatchAttempt:
    """Internal outcome of bounded validation attempts for one semantic batch."""

    response: _SemanticBatchResult | None
    calls: int
    provider_error: ModelProviderError | None = None


class SourceEvaluator:
    """Rank processed candidates using bounded semantic and deterministic signals."""

    def __init__(
        self,
        model: StructuredOutputModel | None = None,
        *,
        policy: EvaluationPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Configure explicit dependencies without performing evaluation or I/O."""
        self._model = model
        self._policy = policy or EvaluationPolicy()
        self._clock = clock or (lambda: datetime.now(UTC))

    def evaluate(
        self,
        processed: SourceProcessingResult,
        plan: CollectionPlan,
    ) -> SourceEvaluationResult:
        """Evaluate and rank every processed candidate without fetching source content."""
        if processed.request_id != plan.request_id:
            msg = "source processing result request_id does not match the collection plan"
            raise ValueError(msg)
        candidates = tuple(processed.candidates)
        if not candidates:
            return SourceEvaluationResult(
                request_id=plan.request_id,
                policy=self._policy,
                status=EvaluationStatus.NO_SOURCES,
                source_count=0,
                assessed_count=0,
                semantic_evaluated_count=0,
                model_call_count=0,
                warnings=processed.warnings,
            )

        states = {
            candidate.source_id: self._deterministic(candidate, plan) for candidate in candidates
        }
        semantic_status = {
            candidate.source_id: SemanticEvaluationStatus.SKIPPED_BUDGET for candidate in candidates
        }
        errors: list[str] = []
        warnings = list(processed.warnings)
        model_call_count = 0
        selected = sorted(candidates, key=self._semantic_selection_order)

        if self._model is None:
            semantic_status = {
                candidate.source_id: SemanticEvaluationStatus.FAILED for candidate in candidates
            }
            warnings.append("Semantic evaluation was unavailable; deterministic signals only.")
        else:
            model_call_count = self._apply_semantic_batches(
                selected,
                plan,
                states,
                semantic_status,
                errors,
            )
            if any(
                status is SemanticEvaluationStatus.SKIPPED_BUDGET
                for status in semantic_status.values()
            ):
                warnings.append(
                    "The semantic evaluation budget was exhausted; affected sources retain "
                    "deterministic evaluation only."
                )

        assessed_at = self._clock()
        provisional = [
            self._build_evaluated_source(
                candidate,
                states[candidate.source_id],
                semantic_status[candidate.source_id],
                assessed_at,
                rank=1,
            )
            for candidate in candidates
        ]
        provisional.sort(key=self._ranking_order)
        ranked = tuple(
            item.model_copy(update={"rank": rank}) for rank, item in enumerate(provisional, start=1)
        )
        semantic_count = sum(
            item.semantic_status is SemanticEvaluationStatus.APPLIED for item in ranked
        )
        if semantic_count == len(ranked):
            status = EvaluationStatus.COMPLETED
        elif semantic_count:
            status = EvaluationStatus.PARTIAL
        else:
            status = EvaluationStatus.DETERMINISTIC_ONLY

        result = SourceEvaluationResult(
            request_id=plan.request_id,
            sources=ranked,
            policy=self._policy,
            status=status,
            source_count=len(ranked),
            assessed_count=sum(item.assessment is not None for item in ranked),
            semantic_evaluated_count=semantic_count,
            model_call_count=model_call_count,
            warnings=tuple(dict.fromkeys(warnings)),
            errors=tuple(errors),
        )
        _LOGGER.info(
            "Source evaluation completed sources=%d assessed=%d semantic=%d "
            "model_calls=%d status=%s",
            result.source_count,
            result.assessed_count,
            result.semantic_evaluated_count,
            result.model_call_count,
            result.status.value,
        )
        return result

    def _apply_semantic_batches(
        self,
        candidates: list[SourceCandidate],
        plan: CollectionPlan,
        states: dict[UUID, _CriterionState],
        statuses: dict[UUID, SemanticEvaluationStatus],
        errors: list[str],
    ) -> int:
        """Apply bounded batches and return the exact number of provider calls made."""
        calls = 0
        batch_size = self._policy.semantic_batch_size
        for offset in range(0, len(candidates), batch_size):
            batch = candidates[offset : offset + batch_size]
            if calls >= self._policy.max_model_calls:
                break
            attempt = self._request_semantic_batch(
                batch,
                plan,
                remaining_calls=self._policy.max_model_calls - calls,
            )
            calls += attempt.calls
            if attempt.provider_error is not None:
                for remaining in candidates[offset:]:
                    statuses[remaining.source_id] = SemanticEvaluationStatus.FAILED
                errors.append(
                    "Semantic evaluation provider failure: "
                    f"{type(attempt.provider_error).__name__}."
                )
                return calls
            if attempt.response is None:
                for candidate in batch:
                    statuses[candidate.source_id] = SemanticEvaluationStatus.FAILED
                errors.append("Semantic evaluation returned invalid structured output for a batch.")
                continue

            self._apply_batch_response(batch, attempt.response, states, statuses, errors)
        return calls

    def _apply_batch_response(
        self,
        batch: list[SourceCandidate],
        response: _SemanticBatchResult,
        states: dict[UUID, _CriterionState],
        statuses: dict[UUID, SemanticEvaluationStatus],
        errors: list[str],
    ) -> None:
        """Correlate a partial semantic response without silently dropping candidates."""
        batch_ids = {candidate.source_id for candidate in batch}
        returned_ids = {assessment.source_id for assessment in response.assessments}
        if not returned_ids.issubset(batch_ids):
            for candidate in batch:
                statuses[candidate.source_id] = SemanticEvaluationStatus.FAILED
            errors.append("Semantic evaluation returned an unknown source identifier.")
            return
        by_id = {assessment.source_id: assessment for assessment in response.assessments}
        for candidate in batch:
            semantic = by_id.get(candidate.source_id)
            if semantic is None:
                statuses[candidate.source_id] = SemanticEvaluationStatus.FAILED
                errors.append(f"Semantic evaluation omitted source {candidate.source_id}.")
                continue
            self._merge_semantic(states[candidate.source_id], semantic)
            statuses[candidate.source_id] = SemanticEvaluationStatus.APPLIED

    def _request_semantic_batch(
        self,
        batch: list[SourceCandidate],
        plan: CollectionPlan,
        *,
        remaining_calls: int,
    ) -> _BatchAttempt:
        """Retry invalid structured output within both validation and global call limits."""
        last_validation_error: ValidationError | None = None
        allowed_attempts = min(self._policy.max_validation_attempts, remaining_calls)
        for attempt_number in range(1, allowed_attempts + 1):
            try:
                response = self._semantic_completion(batch, plan, last_validation_error)
            except ValidationError as error:
                last_validation_error = error
            except ModelProviderError as error:
                return _BatchAttempt(
                    response=None,
                    calls=attempt_number,
                    provider_error=error,
                )
            else:
                return _BatchAttempt(response=response, calls=attempt_number)
        return _BatchAttempt(response=None, calls=allowed_attempts)

    def _semantic_completion(
        self,
        batch: list[SourceCandidate],
        plan: CollectionPlan,
        previous_error: ValidationError | None,
    ) -> _SemanticBatchResult:
        """Request and validate one semantic batch through the provider-neutral port."""
        if self._model is None:  # pragma: no cover - guarded by evaluate()
            msg = "semantic model is unavailable"
            raise RuntimeError(msg)
        plan_data = {
            "objective": plan.objective,
            "entity_type": plan.dataset_schema.entity_type,
            "fields": [field.model_dump(mode="json") for field in plan.dataset_schema.fields],
            "geographic_scope": plan.search_strategy.geographic_scope,
            "temporal_scope": (
                plan.search_strategy.temporal_scope.model_dump(mode="json")
                if plan.search_strategy.temporal_scope is not None
                else None
            ),
            "inclusion_criteria": plan.collection_constraints.user.inclusion_criteria,
            "exclusion_criteria": plan.collection_constraints.user.exclusion_criteria,
            "quality_requirements": plan.quality_requirements,
        }
        candidate_data = [
            {
                "source_id": str(candidate.source_id),
                "url": str(candidate.normalized_url),
                "title": candidate.title,
                "description": candidate.description,
                "preliminary_type": candidate.classification.source_type.value,
                "type_status": candidate.classification.status.value,
                "search_occurrence_count": len(candidate.provenance),
            }
            for candidate in batch
        ]
        user_prompt = (
            "<collection_plan_data>"
            f"{json.dumps(plan_data)}"
            "</collection_plan_data>\n<candidate_sources_data>"
            f"{json.dumps(candidate_data)}"
            "</candidate_sources_data>"
        )
        if previous_error is not None:
            user_prompt += (
                "\n<previous_validation_error_data>"
                f"{json.dumps(str(previous_error))}"
                "</previous_validation_error_data>"
            )
        raw = self._model.complete(
            system_prompt=SOURCE_EVALUATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema=cast("dict[str, object]", _SemanticBatchResult.model_json_schema()),
        )
        return _SEMANTIC_RESULT_ADAPTER.validate_json(raw)

    @staticmethod
    def _deterministic(candidate: SourceCandidate, plan: CollectionPlan) -> _CriterionState:
        """Build available scores only from explicit, reproducible metadata."""
        state = _CriterionState()
        hostname = urlsplit(str(candidate.normalized_url)).hostname or ""
        required_domains = plan.collection_constraints.user.required_domains
        required_match = _matches_domain(hostname, required_domains)
        if required_match:
            state.add(
                EvaluationCriterion.AUTHORITY,
                90.0,
                origin=EvidenceOrigin.DETERMINISTIC,
                description="The source matches an explicit required domain.",
                limitation=(
                    "A domain requirement indicates preference, not verified publisher authority."
                ),
            )
        elif candidate.matches_preferred_domain:
            state.add(
                EvaluationCriterion.AUTHORITY,
                80.0,
                origin=EvidenceOrigin.DETERMINISTIC,
                description="The source matches a preferred domain in the collection plan.",
                limitation=(
                    "Domain preference alone does not prove reliability or publisher identity."
                ),
            )

        temporal_scope = plan.search_strategy.temporal_scope
        publication_dates = [
            item.published_at.date()
            for item in candidate.provenance
            if item.published_at is not None
        ]
        if temporal_scope is not None and publication_dates:
            published_on = max(publication_dates)
            freshness = _temporal_score(published_on, temporal_scope)
            state.add(
                EvaluationCriterion.FRESHNESS,
                freshness,
                origin=EvidenceOrigin.DETERMINISTIC,
                description=(
                    f"The latest available publication date is {published_on.isoformat()} relative "
                    "to the requested temporal scope."
                ),
                limitation=(
                    "Search metadata publication time may not represent the period covered by the "
                    "source."
                ),
            )

        if candidate.classification.status is SourceTypeStatus.INFERRED:
            score = _STRUCTURED_EXPLOITABILITY.get(candidate.classification.source_type)
            if score is not None:
                state.add(
                    EvaluationCriterion.EXPLOITABILITY,
                    score,
                    origin=EvidenceOrigin.DETERMINISTIC,
                    description=(
                        "The URL suggests the preliminary technical type "
                        f"{candidate.classification.source_type.value}."
                    ),
                    limitation=(
                        "The format, accessibility, and parser compatibility are unverified until "
                        "the source is fetched safely."
                    ),
                )
        return state

    @staticmethod
    def _merge_semantic(
        state: _CriterionState,
        semantic: _SemanticSourceAssessment,
    ) -> None:
        """Merge validated semantic criteria without overwriting deterministic authority or time."""
        limitation = (
            "; ".join(semantic.limitations)
            if semantic.limitations
            else "The estimate uses search metadata only; source content was not fetched."
        )
        values = (
            (EvaluationCriterion.RELEVANCE, semantic.relevance_score, semantic.relevance_reason),
            (EvaluationCriterion.COVERAGE, semantic.coverage_score, semantic.coverage_reason),
            (
                EvaluationCriterion.EXPLOITABILITY,
                semantic.exploitability_score,
                semantic.exploitability_reason,
            ),
        )
        for criterion, score, reason in values:
            if score is not None and reason is not None:
                state.add(
                    criterion,
                    score,
                    origin=EvidenceOrigin.SEMANTIC,
                    description=reason,
                    limitation=limitation,
                )

    def _build_evaluated_source(
        self,
        candidate: SourceCandidate,
        state: _CriterionState,
        semantic_status: SemanticEvaluationStatus,
        assessed_at: datetime,
        *,
        rank: int,
    ) -> EvaluatedSource:
        """Create one immutable result and aggregate only available criteria."""
        if not state.scores:
            return EvaluatedSource(
                candidate=candidate,
                assessment=None,
                overall_score=None,
                priority=SourcePriority.NORMAL,
                rank=rank,
                semantic_status=semantic_status,
            )
        overall = self._aggregate(state.scores)
        warnings = tuple(dict.fromkeys(evidence.limitation for evidence in state.evidence))
        assessment = SourceAssessment(
            **{field: state.scores.get(criterion) for criterion, field in _SCORE_FIELDS.items()},
            assessment_reason=" ".join(evidence.description for evidence in state.evidence),
            warnings=warnings,
            assessed_at=assessed_at,
        )
        return EvaluatedSource(
            candidate=candidate,
            assessment=assessment,
            evidence=tuple(state.evidence),
            overall_score=overall,
            priority=self._priority(overall),
            rank=rank,
            semantic_status=semantic_status,
        )

    def _aggregate(self, scores: dict[EvaluationCriterion, float]) -> float:
        """Return a weighted score renormalized across available criteria only."""
        weights = self._policy.weights
        criterion_weights = {
            EvaluationCriterion.RELEVANCE: weights.relevance,
            EvaluationCriterion.AUTHORITY: weights.authority,
            EvaluationCriterion.FRESHNESS: weights.freshness,
            EvaluationCriterion.COVERAGE: weights.coverage,
            EvaluationCriterion.EXPLOITABILITY: weights.exploitability,
        }
        available_weight = sum(criterion_weights[criterion] for criterion in scores)
        if available_weight == 0:
            return 0.0
        value = sum(scores[criterion] * criterion_weights[criterion] for criterion in scores)
        return round(value / available_weight, 2)

    def _priority(self, score: float) -> SourcePriority:
        """Map aggregate score bands to scheduling hints without filtering sources."""
        if score >= self._policy.high_priority_threshold:
            return SourcePriority.HIGH
        if score < self._policy.low_priority_threshold:
            return SourcePriority.LOW
        return SourcePriority.NORMAL

    @staticmethod
    def _semantic_selection_order(candidate: SourceCandidate) -> tuple[bool, bool, bool, int, str]:
        """Spend semantic budget first where metadata can support a useful assessment."""
        has_publication = any(item.published_at is not None for item in candidate.provenance)
        best_rank = min(item.rank for item in candidate.provenance)
        return (
            not candidate.matches_preferred_domain,
            candidate.description is None,
            not has_publication,
            best_rank,
            str(candidate.normalized_url),
        )

    @staticmethod
    def _ranking_order(item: EvaluatedSource) -> tuple[float, int, str, str]:
        """Rank by aggregate score and deterministic metadata tie-breakers."""
        best_rank = min(entry.rank for entry in item.candidate.provenance)
        score = item.overall_score if item.overall_score is not None else -1.0
        return (-score, best_rank, str(item.candidate.normalized_url), item.candidate.source_id.hex)


def _matches_domain(hostname: str, domains: Iterable[str]) -> bool:
    """Match an exact domain or subdomain without trusting lookalike suffixes."""
    normalized = hostname.casefold().rstrip(".")
    return any(
        normalized == str(domain).casefold().lstrip(".")
        or normalized.endswith(f".{str(domain).casefold().lstrip('.')}")
        for domain in domains
    )


def _temporal_score(published_on: date, scope: TemporalScope) -> float:
    """Score date proximity with a transparent two-year linear decay outside the scope."""
    if scope.start_date is not None and published_on < scope.start_date:
        distance = (scope.start_date - published_on).days
    elif scope.end_date is not None and published_on > scope.end_date:
        distance = (published_on - scope.end_date).days
    else:
        return 100.0
    return round(max(0.0, 100.0 * (1.0 - distance / 730.0)), 2)

 