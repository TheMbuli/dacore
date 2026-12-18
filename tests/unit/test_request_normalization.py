"""Unit tests for request normalization."""

from agentic_scraper.workflows.request_normalization import RequestState, normalize_query_node


def test_normalize_query_node_collapses_whitespace() -> None:
    """The node should deterministically collapse all whitespace runs."""
    state: RequestState = {
        "original_query": "  Find   data\nfor Lubumbashi.  ",
        "normalized_query": "",
    }

    result = normalize_query_node(state)

    assert result == {
        "original_query": state["original_query"],
        "normalized_query": "Find data for Lubumbashi.",
    }
