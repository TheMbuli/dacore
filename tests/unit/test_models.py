"""Tests for request models."""

import pytest
from pydantic import ValidationError

from agentic_scraper.models.requests import DatasetRequest


def test_dataset_request_rejects_blank_query() -> None:
    """Whitespace-only requests should not enter the workflow."""
    with pytest.raises(ValidationError, match="non-whitespace"):
        DatasetRequest(query=" \n\t ")


def test_dataset_request_is_immutable() -> None:
    """Validated request contracts should not change in transit."""
    request = DatasetRequest(query="A dataset")

    with pytest.raises(ValidationError):
        request.query = "Another dataset"  # type: ignore[misc]  # Intentional mutation attempt.
