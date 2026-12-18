"""Unit tests for deterministic planning workflow guards."""

import pytest

from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.workflows.planning import (
    PlanningState,
    route_planning_result,
    validate_planning_result_node,
)


def incomplete_state(dataset_request: DatasetRequest) -> PlanningState:
    """Return state before the planning result has been generated."""
    return {
        "request": dataset_request,
        "normalized_prompt": dataset_request.prompt,
        "planning_result": None,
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
