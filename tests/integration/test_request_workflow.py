"""Integration tests for the minimal LangGraph workflow."""

import json

import pytest

from agentic_scraper.__main__ import main
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.workflows.request_normalization import normalize_dataset_request


@pytest.mark.integration
def test_workflow_returns_structured_result(dataset_request: DatasetRequest) -> None:
    """The compiled graph should return a validated structured result."""
    result = normalize_dataset_request(dataset_request)

    assert result.original_query == dataset_request.query
    assert result.normalized_query == "Find public transport data for Lubumbashi."


@pytest.mark.integration
def test_cli_prints_json_result(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI should execute the workflow and emit machine-readable output."""
    exit_code = main(["  Find   data for Lubumbashi.  "])

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["normalized_query"] == "Find data for Lubumbashi."
