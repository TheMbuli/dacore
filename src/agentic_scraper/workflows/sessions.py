"""Session lifecycle facade over the checkpointed planning graph."""

from typing import cast
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agentic_scraper.agents.planning import PlanningAgent
from agentic_scraper.models.planning import (
    ClarificationRequired,
    ClarificationResponse,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.sessions import PlanningSessionSnapshot, PlanningSessionStatus
from agentic_scraper.workflows.planning import (
    PlanningState,
    build_planning_graph,
    initial_planning_state,
    validate_clarification_response,
)


class PlanningSessionError(RuntimeError):
    """Base class for invalid planning session operations."""


class UnknownPlanningSessionError(PlanningSessionError):
    """Raised when no checkpoint exists for a session identifier."""


class PlanningSessionAlreadyExistsError(PlanningSessionError):
    """Raised when starting a session with an existing identifier."""


class PlanningSessionNotSuspendedError(PlanningSessionError):
    """Raised when a caller attempts to resume a non-suspended session."""


class InvalidClarificationResponseError(PlanningSessionError):
    """Raised when a response does not fully match the pending clarification."""


class PlanningSessionManager:
    """Start, inspect, resume, and cancel isolated in-memory planning threads."""

    def __init__(
        self,
        agent: PlanningAgent,
        *,
        max_clarification_cycles: int,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        """Compile one checkpointed graph shared by isolated thread identifiers."""
        if max_clarification_cycles < 1:
            msg = "max_clarification_cycles must be positive"
            raise ValueError(msg)
        self._max_clarification_cycles = max_clarification_cycles
        self._graph = build_planning_graph(
            agent,
            checkpointer=checkpointer or InMemorySaver(),
        )

    def start(
        self,
        request: DatasetRequest,
        *,
        session_id: UUID | None = None,
    ) -> PlanningSessionSnapshot:
        """Start a new planning thread and run until completion or interruption."""
        resolved_session_id = session_id or uuid4()
        config = self._config(resolved_session_id)
        if self._graph.get_state(config).values:
            msg = f"planning session already exists: {resolved_session_id}"
            raise PlanningSessionAlreadyExistsError(msg)
        self._graph.invoke(
            initial_planning_state(
                request,
                max_clarification_cycles=self._max_clarification_cycles,
            ),
            config,
        )
        return self.get(resolved_session_id)

    def resume(
        self,
        session_id: UUID,
        response: ClarificationResponse,
    ) -> PlanningSessionSnapshot:
        """Validate human input and resume the matching suspended thread."""
        current = self.get(session_id)
        if current.status is not PlanningSessionStatus.SUSPENDED:
            msg = f"planning session is not suspended: {session_id}"
            raise PlanningSessionNotSuspendedError(msg)
        if not isinstance(current.result, ClarificationRequired):
            msg = "suspended session does not contain a clarification request"
            raise PlanningSessionNotSuspendedError(msg)
        try:
            validate_clarification_response(response, current.result.clarification)
        except ValueError as error:
            raise InvalidClarificationResponseError(str(error)) from error

        self._graph.invoke(
            Command(resume=response.model_dump(mode="json")),
            self._config(session_id),
        )
        return self.get(session_id)

    def cancel(self, session_id: UUID) -> PlanningSessionSnapshot:
        """Cancel a suspended thread through the same typed interrupt response."""
        current = self.get(session_id)
        if current.status is not PlanningSessionStatus.SUSPENDED:
            msg = f"planning session is not suspended: {session_id}"
            raise PlanningSessionNotSuspendedError(msg)
        if not isinstance(current.result, ClarificationRequired):
            msg = "suspended session does not contain a clarification request"
            raise PlanningSessionNotSuspendedError(msg)
        clarification = current.result.clarification
        response = ClarificationResponse(
            action="cancel",
            request_id=clarification.request_id,
            clarification_id=clarification.clarification_id,
        )
        return self.resume(session_id, response)

    def get(self, session_id: UUID) -> PlanningSessionSnapshot:
        """Read the latest checkpoint and derive its externally visible lifecycle state."""
        snapshot = self._graph.get_state(self._config(session_id))
        if not snapshot.values:
            msg = f"unknown planning session: {session_id}"
            raise UnknownPlanningSessionError(msg)
        state = cast("PlanningState", snapshot.values)
        result = state["planning_result"]
        if result is None:
            msg = "planning session checkpoint has no result"
            raise PlanningSessionError(msg)
        is_suspended = any(task.interrupts for task in snapshot.tasks)
        status = (
            PlanningSessionStatus.SUSPENDED if is_suspended else PlanningSessionStatus.COMPLETED
        )
        return PlanningSessionSnapshot(
            session_id=session_id,
            status=status,
            original_request=state["original_request"],
            result=result,
            clarification_history=state["clarification_history"],
            clarification_cycles=state["clarification_cycles"],
        )

    @staticmethod
    def _config(session_id: UUID) -> RunnableConfig:
        """Build the stable thread-scoped persistence configuration."""
        return {"configurable": {"thread_id": str(session_id)}}
