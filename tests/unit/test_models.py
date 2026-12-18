"""Tests for request models."""

import pytest
from pydantic import ValidationError

from agentic_scraper.models.requests import DatasetRequest


def test_dataset_request_rejects_blank_query() -> None:
    """Whitespace-only requests should not enter the workflow."""
    with pytest.raises(ValidationError, match="non-whitespace"):
        DatasetRequest(prompt=" \n\t ")


def test_dataset_request_accepts_legacy_query_alias() -> None:
    """The original query input name should remain accepted during migration."""
    request = DatasetRequest.model_validate({"query": "Find datasets", "language": "en-US"})

    assert request.prompt == "Find datasets"
    assert request.query == request.prompt


def test_dataset_request_rejects_invalid_language_and_blank_constraint() -> None:
    """Input metadata should be structurally valid before planning."""
    with pytest.raises(ValidationError):
        DatasetRequest(prompt="Find data", language="english")
    with pytest.raises(ValidationError, match="user constraints"):
        DatasetRequest(prompt="Find data", user_constraints=("  ",))


def test_dataset_request_is_immutable() -> None:
    """Validated request contracts should not change in transit."""
    request = DatasetRequest(prompt="A dataset")

    with pytest.raises(ValidationError):
        request.query = "Another dataset"  # type: ignore[misc]  # Intentional mutation attempt.
