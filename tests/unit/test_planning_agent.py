"""Unit tests for planning agent orchestration."""

from collections.abc import Mapping
from uuid import UUID

import pytest

from agentic_scraper.agents.planning import InvalidPlanningResponseError, PlanningAgent
from agentic_scraper.interfaces.structured_output import ModelUnavailableError
from agentic_scraper.models.planning import (
    ClarificationAnswer,
    ClarificationExchange,
    ClarificationRequired,
    ClarificationResponse,
    PlanReady,
)
from agentic_scraper.models.requests import DatasetRequest

EXPECTED_RETRY_CALLS = 2


class QueueModel:
    """Deterministic structured-output model returning queued values."""

    def __init__(self, responses: list[str | Exception]) -> None:
        """Store responses in call order."""
        self.responses = responses
        self.prompts: list[tuple[str, str]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Mapping[str, object],
    ) -> str:
        """Record a call and return or raise the next queued response."""
        assert json_schema["discriminator"]
        self.prompts.append((system_prompt, user_prompt))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_complete_request_returns_validated_plan(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """A valid structured response should produce a complete collection plan."""
    model = QueueModel([plan_ready.model_dump_json()])
    agent = PlanningAgent(model, max_validation_attempts=2)

    result = agent.plan(dataset_request)

    assert result == plan_ready
    system_prompt, user_prompt = model.prompts[0]
    assert dataset_request.prompt not in system_prompt
    assert "<dataset_request>" in user_prompt


def test_ambiguous_request_returns_clarification(
    clarification_required: ClarificationRequired,
) -> None:
    """A valid clarification response should remain distinct from a plan."""
    ambiguous_request = DatasetRequest(
        request_id=clarification_required.clarification.request_id,
        prompt="Create a dataset of local suppliers.",
    )
    model = QueueModel([clarification_required.model_dump_json()])

    result = PlanningAgent(model, max_validation_attempts=1).plan(ambiguous_request)

    assert isinstance(result, ClarificationRequired)
    assert result.clarification.questions


def test_invalid_output_is_retried_with_correction_context(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """Schema-invalid output should receive one bounded correction attempt."""
    model = QueueModel(["{}", plan_ready.model_dump_json()])

    result = PlanningAgent(model, max_validation_attempts=2).plan(dataset_request)

    assert result == plan_ready
    assert len(model.prompts) == EXPECTED_RETRY_CALLS
    assert "previous response was rejected" in model.prompts[1][1]


def test_mismatched_request_id_is_retried(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """A model must not replace the correlation identifier supplied by the application."""
    wrong_plan = plan_ready.plan.model_copy(
        update={"request_id": UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")}
    )
    mismatched_result = plan_ready.model_copy(update={"plan": wrong_plan})
    model = QueueModel([mismatched_result.model_dump_json(), plan_ready.model_dump_json()])

    result = PlanningAgent(model, max_validation_attempts=2).plan(dataset_request)

    assert result == plan_ready
    assert len(model.prompts) == EXPECTED_RETRY_CALLS


def test_answered_clarifications_are_included_as_structured_context(
    dataset_request: DatasetRequest,
    clarification_required: ClarificationRequired,
    plan_ready: PlanReady,
) -> None:
    """Every prior human answer should be passed separately from the original request."""
    clarification = clarification_required.clarification
    response = ClarificationResponse(
        action="answer",
        request_id=clarification.request_id,
        clarification_id=clarification.clarification_id,
        answers=(
            ClarificationAnswer(
                question=clarification.questions[0],
                answer="DR Congo and Rwanda",
            ),
        ),
    )
    exchange = ClarificationExchange(request=clarification, response=response)
    model = QueueModel([plan_ready.model_dump_json()])

    result = PlanningAgent(model, max_validation_attempts=1).plan(
        dataset_request,
        (exchange,),
    )

    assert result == plan_ready
    assert "<clarification_history>" in model.prompts[0][1]
    assert "DR Congo and Rwanda" in model.prompts[0][1]


def test_invalid_output_exhausts_attempt_limit(dataset_request: DatasetRequest) -> None:
    """Repeated invalid responses should fail after exactly the configured limit."""
    model = QueueModel(["not-json", "{}"])

    with pytest.raises(InvalidPlanningResponseError, match="after 2 attempt"):
        PlanningAgent(model, max_validation_attempts=2).plan(dataset_request)

    assert len(model.prompts) == EXPECTED_RETRY_CALLS


def test_provider_error_is_not_retried(dataset_request: DatasetRequest) -> None:
    """Provider availability failures should be surfaced immediately."""
    model = QueueModel([ModelUnavailableError("offline")])

    with pytest.raises(ModelUnavailableError, match="offline"):
        PlanningAgent(model, max_validation_attempts=3).plan(dataset_request)

    assert len(model.prompts) == 1


def test_agent_rejects_non_positive_attempt_limit() -> None:
    """Retry configuration should always allow at least one attempt."""
    with pytest.raises(ValueError, match="must be positive"):
        PlanningAgent(QueueModel([]), max_validation_attempts=0)
