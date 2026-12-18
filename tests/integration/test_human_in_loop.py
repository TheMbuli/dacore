"""Integration tests for checkpointed human-in-the-loop planning sessions."""

import json
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr, ValidationError

from agentic_scraper.__main__ import create_planning_agent, main
from agentic_scraper.agents.planning import PlanningAgent
from agentic_scraper.core.config import Settings, get_settings
from agentic_scraper.models.planning import (
    ClarificationAnswer,
    ClarificationExchange,
    ClarificationRequest,
    ClarificationRequired,
    ClarificationResponse,
    PlanningResult,
    PlanningTerminated,
    PlanReady,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.sessions import PlanningSessionStatus
from agentic_scraper.workflows.sessions import (
    InvalidClarificationResponseError,
    PlanningSessionAlreadyExistsError,
    PlanningSessionManager,
    PlanningSessionNotSuspendedError,
    UnknownPlanningSessionError,
)

EXPECTED_CLARIFICATION_CYCLES = 2


class ScriptedAgent(PlanningAgent):
    """Return request-specific planning results in deterministic order."""

    def __init__(self, scripts: dict[UUID, list[PlanningResult]]) -> None:
        """Store scripts and observed clarification histories by request identifier."""
        self.scripts = scripts
        self.observed_history: dict[UUID, list[tuple[ClarificationExchange, ...]]] = {}

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Return the next result for a request and record the supplied history."""
        self.observed_history.setdefault(request.request_id, []).append(clarification_history)
        return self.scripts[request.request_id].pop(0)


class InteractiveAgent(PlanningAgent):
    """Request one clarification before returning a fixture plan."""

    def __init__(self, plan: PlanReady) -> None:
        """Store the plan template and observed histories."""
        self._plan = plan
        self.histories: list[tuple[ClarificationExchange, ...]] = []

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Clarify on the first call and complete after receiving an answer."""
        self.histories.append(clarification_history)
        if not clarification_history:
            return clarification_result(request.request_id, "Which countries should be included?")
        plan = self._plan.plan.model_copy(update={"request_id": request.request_id})
        return self._plan.model_copy(update={"plan": plan})


class AlwaysClarifyingAgent(PlanningAgent):
    """Return a fresh clarification on every planning attempt."""

    def __init__(self) -> None:
        """Create a deterministic agent with no model dependency."""

    def plan(
        self,
        request: DatasetRequest,
        clarification_history: tuple[ClarificationExchange, ...] = (),
    ) -> PlanningResult:
        """Request more information regardless of prior answers."""
        cycle = len(clarification_history) + 1
        return clarification_result(request.request_id, f"Question for cycle {cycle}?")


def clarification_result(request_id: UUID, *questions: str) -> ClarificationRequired:
    """Build a clarification result associated with a request."""
    return ClarificationRequired(
        status="clarification_required",
        clarification=ClarificationRequest(
            request_id=request_id,
            questions=questions,
            missing_information=("scope",),
            reason="The scope is required before planning can continue.",
        ),
    )


def aligned_plan(plan_ready: PlanReady, request_id: UUID) -> PlanReady:
    """Align a plan fixture with a request identifier."""
    return plan_ready.model_copy(
        update={"plan": plan_ready.plan.model_copy(update={"request_id": request_id})}
    )


def answer_pending(
    result: ClarificationRequired,
    *answers: str,
) -> ClarificationResponse:
    """Build a fully correlated response for the pending questions."""
    clarification = result.clarification
    return ClarificationResponse(
        action="answer",
        request_id=clarification.request_id,
        clarification_id=clarification.clarification_id,
        answers=tuple(
            ClarificationAnswer(question=question, answer=answer)
            for question, answer in zip(clarification.questions, answers, strict=True)
        ),
    )


@pytest.mark.integration
def test_session_completes_without_clarification(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """A sufficient request should complete without creating clarification history."""
    manager = PlanningSessionManager(
        ScriptedAgent({dataset_request.request_id: [plan_ready]}),
        max_clarification_cycles=3,
    )

    snapshot = manager.start(dataset_request)

    assert snapshot.status is PlanningSessionStatus.COMPLETED
    assert snapshot.result == plan_ready
    assert snapshot.clarification_history == ()


@pytest.mark.integration
def test_interrupt_resume_preserves_original_request_and_history(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """A typed resume should retain original input and add one chronological exchange."""
    clarification = clarification_result(dataset_request.request_id, "Which area?")
    agent = ScriptedAgent({dataset_request.request_id: [clarification, plan_ready]})
    manager = PlanningSessionManager(agent, max_clarification_cycles=3)

    suspended = manager.start(dataset_request)
    assert suspended.status is PlanningSessionStatus.SUSPENDED
    assert isinstance(suspended.result, ClarificationRequired)

    completed = manager.resume(suspended.session_id, answer_pending(suspended.result, "Katanga"))

    assert completed.status is PlanningSessionStatus.COMPLETED
    assert completed.original_request == dataset_request
    assert completed.original_request.prompt == dataset_request.prompt
    assert completed.clarification_cycles == 1
    assert completed.clarification_history[0].response.answers[0].answer == "Katanga"
    assert len(agent.observed_history[dataset_request.request_id][-1]) == 1


@pytest.mark.integration
def test_multiple_clarification_cycles_are_retained(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """Repeated interrupts should retain every exchange and eventually complete."""
    first = clarification_result(dataset_request.request_id, "Which countries?")
    second = clarification_result(dataset_request.request_id, "Which sectors?")
    manager = PlanningSessionManager(
        ScriptedAgent({dataset_request.request_id: [first, second, plan_ready]}),
        max_clarification_cycles=3,
    )

    snapshot = manager.start(dataset_request)
    assert isinstance(snapshot.result, ClarificationRequired)
    snapshot = manager.resume(snapshot.session_id, answer_pending(snapshot.result, "DR Congo"))
    assert isinstance(snapshot.result, ClarificationRequired)
    snapshot = manager.resume(snapshot.session_id, answer_pending(snapshot.result, "Fintech"))

    assert snapshot.status is PlanningSessionStatus.COMPLETED
    assert snapshot.clarification_cycles == EXPECTED_CLARIFICATION_CYCLES
    assert [exchange.response.answers[0].answer for exchange in snapshot.clarification_history] == [
        "DR Congo",
        "Fintech",
    ]


@pytest.mark.integration
def test_sessions_are_isolated_and_reject_cross_session_response(plan_ready: PlanReady) -> None:
    """One thread must not consume another thread's clarification response or checkpoint."""
    first_request = DatasetRequest(prompt="Dataset A")
    second_request = DatasetRequest(prompt="Dataset B")
    first_clarification = clarification_result(first_request.request_id, "Question A?")
    second_clarification = clarification_result(second_request.request_id, "Question B?")
    manager = PlanningSessionManager(
        ScriptedAgent(
            {
                first_request.request_id: [
                    first_clarification,
                    aligned_plan(plan_ready, first_request.request_id),
                ],
                second_request.request_id: [
                    second_clarification,
                    aligned_plan(plan_ready, second_request.request_id),
                ],
            }
        ),
        max_clarification_cycles=3,
    )
    first = manager.start(first_request)
    second = manager.start(second_request)
    assert isinstance(first.result, ClarificationRequired)
    assert isinstance(second.result, ClarificationRequired)

    with pytest.raises(InvalidClarificationResponseError, match="different dataset request"):
        manager.resume(second.session_id, answer_pending(first.result, "Answer A"))

    first = manager.resume(first.session_id, answer_pending(first.result, "Answer A"))
    assert first.status is PlanningSessionStatus.COMPLETED
    assert manager.get(second.session_id).status is PlanningSessionStatus.SUSPENDED


@pytest.mark.integration
def test_clarification_limit_terminates_without_inventing_plan(
    dataset_request: DatasetRequest,
) -> None:
    """A clarification beyond the configured limit should terminate deterministically."""
    first = clarification_result(dataset_request.request_id, "First question?")
    second = clarification_result(dataset_request.request_id, "Still missing?")
    manager = PlanningSessionManager(
        ScriptedAgent({dataset_request.request_id: [first, second]}),
        max_clarification_cycles=1,
    )

    snapshot = manager.start(dataset_request)
    assert isinstance(snapshot.result, ClarificationRequired)
    snapshot = manager.resume(snapshot.session_id, answer_pending(snapshot.result, "Answer"))

    assert snapshot.status is PlanningSessionStatus.COMPLETED
    assert isinstance(snapshot.result, PlanningTerminated)
    assert snapshot.result.reason == "clarification_limit_reached"
    assert len(snapshot.result.clarification_history) == 1


@pytest.mark.integration
def test_session_can_be_cancelled(dataset_request: DatasetRequest) -> None:
    """Cancellation should finish a suspended thread without another model call."""
    clarification = clarification_result(dataset_request.request_id, "Continue?")
    agent = ScriptedAgent({dataset_request.request_id: [clarification]})
    manager = PlanningSessionManager(agent, max_clarification_cycles=3)
    suspended = manager.start(dataset_request)

    cancelled = manager.cancel(suspended.session_id)

    assert cancelled.status is PlanningSessionStatus.COMPLETED
    assert isinstance(cancelled.result, PlanningTerminated)
    assert cancelled.result.reason == "cancelled"
    assert len(agent.observed_history[dataset_request.request_id]) == 1


@pytest.mark.integration
def test_invalid_resume_operations_are_explicit(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """Unknown, duplicate, completed, stale, and partial session operations should fail."""
    clarification = clarification_result(dataset_request.request_id, "Country?", "Sector?")
    manager = PlanningSessionManager(
        ScriptedAgent({dataset_request.request_id: [clarification, plan_ready]}),
        max_clarification_cycles=3,
    )
    session_id = uuid4()
    with pytest.raises(UnknownPlanningSessionError):
        manager.get(session_id)

    suspended = manager.start(dataset_request, session_id=session_id)
    with pytest.raises(PlanningSessionAlreadyExistsError):
        manager.start(dataset_request, session_id=session_id)
    assert isinstance(suspended.result, ClarificationRequired)
    valid = answer_pending(suspended.result, "DR Congo", "Fintech")
    stale = valid.model_copy(update={"clarification_id": uuid4()})
    with pytest.raises(InvalidClarificationResponseError, match="stale"):
        manager.resume(session_id, stale)
    partial = valid.model_copy(update={"answers": valid.answers[:1]})
    with pytest.raises(InvalidClarificationResponseError, match="missing answers"):
        manager.resume(session_id, partial)
    extra_answer = ClarificationAnswer(question="Unexpected?", answer="Unexpected answer")
    unexpected = valid.model_copy(update={"answers": (*valid.answers, extra_answer)})
    with pytest.raises(InvalidClarificationResponseError, match="unexpected questions"):
        manager.resume(session_id, unexpected)

    completed = manager.resume(session_id, valid)
    assert completed.status is PlanningSessionStatus.COMPLETED
    with pytest.raises(PlanningSessionNotSuspendedError):
        manager.resume(session_id, valid)
    with pytest.raises(PlanningSessionNotSuspendedError):
        manager.cancel(session_id)


def test_clarification_response_rejects_empty_duplicate_and_cancel_answers() -> None:
    """Response contracts should reject empty, duplicate, and cancellation answer payloads."""
    request_id = uuid4()
    clarification_id = uuid4()
    with pytest.raises(ValidationError, match="at least one answer"):
        ClarificationResponse(
            action="answer",
            request_id=request_id,
            clarification_id=clarification_id,
        )
    duplicate = ClarificationAnswer(question="Country?", answer="DR Congo")
    with pytest.raises(ValidationError, match="only once"):
        ClarificationResponse(
            action="answer",
            request_id=request_id,
            clarification_id=clarification_id,
            answers=(duplicate, duplicate),
        )
    with pytest.raises(ValidationError, match="must not contain answers"):
        ClarificationResponse(
            action="cancel",
            request_id=request_id,
            clarification_id=clarification_id,
            answers=(duplicate,),
        )


def test_clarification_exchange_rejects_cancelled_and_mismatched_responses() -> None:
    """History entries should be answered and match both correlation identifiers."""
    request = ClarificationRequest(
        request_id=uuid4(),
        questions=("Country?",),
        missing_information=("country",),
        reason="Country is required.",
    )
    cancelled = ClarificationResponse(
        action="cancel",
        request_id=request.request_id,
        clarification_id=request.clarification_id,
    )
    with pytest.raises(ValidationError, match="answered exchanges only"):
        ClarificationExchange(request=request, response=cancelled)

    answer = ClarificationAnswer(question="Country?", answer="DR Congo")
    wrong_request = ClarificationResponse(
        action="answer",
        request_id=uuid4(),
        clarification_id=request.clarification_id,
        answers=(answer,),
    )
    with pytest.raises(ValidationError, match="request_id does not match"):
        ClarificationExchange(request=request, response=wrong_request)

    wrong_clarification = ClarificationResponse(
        action="answer",
        request_id=request.request_id,
        clarification_id=uuid4(),
        answers=(answer,),
    )
    with pytest.raises(ValidationError, match="clarification_id does not match"):
        ClarificationExchange(request=request, response=wrong_clarification)


@pytest.mark.integration
def test_cli_interactive_resumes_and_prints_final_json(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Interactive CLI should collect answers, resume, and print the final plan."""
    answers = iter(["DR Congo and Rwanda"])
    agent = InteractiveAgent(plan_ready)

    exit_code = main(
        ["Create a dataset of African startups", "--interactive"],
        agent=agent,
        input_func=lambda _prompt: next(answers),
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Clarification required" in output
    assert "Resuming planning" in output
    assert '"status": "plan_ready"' in output
    assert agent.histories[-1][0].response.answers[0].answer == "DR Congo and Rwanda"


@pytest.mark.integration
def test_cli_non_interactive_preserves_clarification_json_behavior(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default CLI mode should return the first clarification without reading stdin."""

    def reject_input(_prompt: str) -> str:
        msg = "non-interactive mode must not request input"
        raise AssertionError(msg)

    exit_code = main(
        ["Create a dataset of local suppliers"],
        agent=InteractiveAgent(plan_ready),
        input_func=reject_input,
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["status"] == "clarification_required"


@pytest.mark.integration
def test_cli_interactive_supports_cancellation(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The interactive cancellation command should return an explicit terminal result."""
    exit_code = main(
        ["Create a dataset", "--interactive"],
        agent=InteractiveAgent(plan_ready),
        input_func=lambda _prompt: "/cancel",
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert '"reason": "cancelled"' in output


@pytest.mark.integration
def test_cli_reprompts_for_empty_input_and_handles_eof_cancellation(
    plan_ready: PlanReady,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Interactive input should reject blanks and translate EOF into cancellation."""
    answers = iter(["", "DR Congo"])
    assert (
        main(
            ["Create a dataset", "--interactive"],
            agent=InteractiveAgent(plan_ready),
            input_func=lambda _prompt: next(answers),
        )
        == 0
    )
    assert "non-empty answer is required" in capsys.readouterr().err

    def raise_eof(_prompt: str) -> str:
        raise EOFError

    assert (
        main(
            ["Create another dataset", "--interactive"],
            agent=InteractiveAgent(plan_ready),
            input_func=raise_eof,
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "Cancelling planning" in captured.err
    assert '"reason": "cancelled"' in captured.out


@pytest.mark.integration
def test_cli_returns_failure_when_clarification_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI should expose exhausted clarification cycles as a failed outcome."""
    monkeypatch.setenv("AGENTIC_SCRAPER_PLANNING_MAX_CLARIFICATION_CYCLES", "1")
    get_settings.cache_clear()
    try:
        exit_code = main(
            ["Create a dataset", "--interactive"],
            agent=AlwaysClarifyingAgent(),
            input_func=lambda _prompt: "Answer",
        )
    finally:
        get_settings.cache_clear()

    assert exit_code == 1
    assert '"reason": "clarification_limit_reached"' in capsys.readouterr().out


def test_cli_composition_and_invalid_request(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The composition root should build an agent and reject blank requests early."""
    settings = Settings(llm_api_key=SecretStr("secret"), _env_file=None)
    assert isinstance(create_planning_agent(settings), PlanningAgent)

    with pytest.raises(SystemExit):
        main(["   "])
    assert "non-whitespace" in capsys.readouterr().err


def test_session_manager_rejects_non_positive_cycle_limit(plan_ready: PlanReady) -> None:
    """A session manager should always allow at least one clarification cycle."""
    with pytest.raises(ValueError, match="must be positive"):
        PlanningSessionManager(InteractiveAgent(plan_ready), max_clarification_cycles=0)


def test_session_contract_round_trips_json(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """Session snapshots should support JSON serialization and deserialization."""
    manager = PlanningSessionManager(
        ScriptedAgent({dataset_request.request_id: [plan_ready]}),
        max_clarification_cycles=3,
    )
    snapshot = manager.start(dataset_request)

    restored = type(snapshot).model_validate_json(snapshot.model_dump_json())

    assert restored == snapshot
