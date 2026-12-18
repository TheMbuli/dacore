"""Unit tests for deterministic planning workflow guards."""

import pytest

from agentic_scraper.models.planning import PlanReady
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.workflows.planning import (
    PlanningState,
    human_clarification_node,
    route_planning_result,
    validate_planning_result_node,
)


def incomplete_state(dataset_request: DatasetRequest) -> PlanningState:
    """Return state before the planning result has been generated."""
    return {
        "original_request": dataset_request,
        "normalized_prompt": dataset_request.prompt,
        "planning_result": None,
        "clarification_history": (),
        "clarification_cycles": 0,
        "max_clarification_cycles": 3,
        "route": None,
    }


def test_validation_requires_agent_result(dataset_request: DatasetRequest) -> None:
    """Validation should fail explicitly if the agent omitted its result."""
    with pytest.raises(ValueError, match="did not produce"):
        validate_planning_result_node(incomplete_state(dataset_request))


def test_routing_requires_validated_route(dataset_request: DatasetRequest) -> None:
    """Routing should fail explicitly before validation selects a branch."""
    with pytest.raises(ValueError, match="has not been selected"):
        route_planning_result(incomplete_state(dataset_request))


def test_human_node_requires_pending_clarification(
    dataset_request: DatasetRequest,
    plan_ready: PlanReady,
) -> None:
    """The interrupt node should reject an invalid route before attempting to pause."""
    state = incomplete_state(dataset_request)
    state["planning_result"] = plan_ready

    with pytest.raises(TypeError, match="requires a pending clarification"):
        human_clarification_node(state)
