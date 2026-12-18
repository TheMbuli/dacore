"""Shared pytest fixtures."""

import pytest

from agentic_scraper.models.requests import DatasetRequest


@pytest.fixture
def dataset_request() -> DatasetRequest:
    """Return a representative dataset request."""
    return DatasetRequest(query="  Find   public transport data\nfor Lubumbashi.  ")
