"""Contracts describing resumable planning session state."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from agentic_scraper.models.planning import (
    ClarificationExchange,
    PlanningOutcome,
)
from agentic_scraper.models.requests import DatasetRequest


class PlanningSessionStatus(StrEnum):
    """Externally observable lifecycle states for a planning session."""

    SUSPENDED = "suspended"
    COMPLETED = "completed"


class PlanningSessionSnapshot(BaseModel):
    """Validated read model of one checkpointed planning thread."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: UUID
    status: PlanningSessionStatus
    original_request: DatasetRequest
    result: PlanningOutcome
    clarification_history: tuple[ClarificationExchange, ...]
    clarification_cycles: int
