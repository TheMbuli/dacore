"""Planning agent orchestration and structured-response validation."""

import json
from typing import cast
from uuid import UUID

from pydantic import TypeAdapter, ValidationError

from agentic_scraper.agents.prompts import PLANNING_SYSTEM_PROMPT
from agentic_scraper.interfaces.structured_output import StructuredOutputModel
from agentic_scraper.models.planning import (
    ClarificationExchange,
    PlanningResult,
    PlanReady,
)
from agentic_scraper.models.requests import DatasetRequest

_PLANNING_RESULT_ADAPTER: TypeAdapter[PlanningResult] = TypeAdapter(
    PlanningResult  # type: ignore[arg-type]  # Pydantic supports annotated discriminated unions.
)


class InvalidPlanningResponseError(RuntimeError):
    """Raised after all structured-output validation attempts fail."""


class PlanningAgent:
    """Transform dataset requests into validated plans using an injected model."""

    def __init__(self, model: StructuredOutputModel, *, max_validation_attempts: int) -> None:
        """Create a planning agent with a bounded number of validation attempts."""
        if max_validation_attempts < 1:
            msg = "max_validation_attempts must be positive"
            raise ValueError(msg)
        self._model = model
        self._max_validation_attempts = max_validation_attempts

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Generate and validate a plan or clarification for one request."""
        schema = cast("dict[str, object]", _PLANNING_RESULT_ADAPTER.json_schema())
        user_prompt = self._build_user_prompt(request, clarification_history, schema)
        last_error: ValidationError | ValueError | None = None

        for attempt in range(1, self._max_validation_attempts + 1):
            attempt_prompt = user_prompt
            if last_error is not None:
                attempt_prompt = self._add_correction_instruction(user_prompt, last_error)
            raw_result = self._model.complete(
                system_prompt=PLANNING_SYSTEM_PROMPT,
                user_prompt=attempt_prompt,
                json_schema=schema,
            )
            try:
                result = _PLANNING_RESULT_ADAPTER.validate_json(raw_result)
                self._validate_request_id(result, request.request_id)
            except (ValidationError, ValueError) as error:
                last_error = error
                if attempt == self._max_validation_attempts:
                    break
            else:
                return result

        msg = f"model output failed validation after {self._max_validation_attempts} attempt(s)"
        raise InvalidPlanningResponseError(msg) from last_error

    @staticmethod
    def _build_user_prompt(
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...],
        schema: dict[str, object],
    ) -> str:
        """Serialize user data separately from system instructions."""
        request_payload = request.model_dump(mode="json")
        history_payload = [exchange.model_dump(mode="json") for exchange in clarification_history]
        return (
            "Create a collection planning result for this user-supplied data:\n"
            f"<dataset_request>{json.dumps(request_payload)}</dataset_request>\n"
            "Previously answered clarification exchanges, in chronological order:\n"
            f"<clarification_history>{json.dumps(history_payload)}</clarification_history>\n"
            "The response must conform to this JSON Schema:\n"
            f"{json.dumps(schema)}"
        )

    @staticmethod
    def _add_correction_instruction(base_prompt: str, error: Exception) -> str:
        """Ask the model to correct structure without exposing internal secrets."""
        return (
            f"{base_prompt}\n"
            "The previous response was rejected by structural validation. Correct the JSON and "
            f"try again. Validation summary: {error}"
        )

    @staticmethod
    def _validate_request_id(result: PlanningResult, expected_request_id: UUID) -> None:
        """Prevent a model response from changing request correlation."""
        result_request_id = (
            result.plan.request_id
            if isinstance(result, PlanReady)
            else result.clarification.request_id
        )
        if result_request_id != expected_request_id:
            msg = "planning result request_id does not match the input request"
            raise ValueError(msg)
