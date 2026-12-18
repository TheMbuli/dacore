"""Minimal LangGraph workflow for request normalization."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_scraper.models.requests import DatasetRequest, NormalizedRequest


class RequestState(TypedDict):
    """Explicit state passed between request workflow nodes."""

    original_query: str
    normalized_query: str


def normalize_query_node(state: RequestState) -> RequestState:
    """Collapse surrounding and repeated whitespace in a user query."""
    return {
        "original_query": state["original_query"],
        "normalized_query": " ".join(state["original_query"].split()),
    }


def build_request_normalization_graph() -> CompiledStateGraph[
    RequestState, None, RequestState, RequestState
]:
    """Build the deterministic request-normalization graph."""
    graph = StateGraph(RequestState)
    graph.add_node("normalize_query", normalize_query_node)
    graph.add_edge(START, "normalize_query")
    graph.add_edge("normalize_query", END)
    return graph.compile()


def normalize_dataset_request(request: DatasetRequest) -> NormalizedRequest:
    """Normalize a validated dataset request through the compiled workflow."""
    graph = build_request_normalization_graph()
    final_state = graph.invoke({"original_query": request.query, "normalized_query": request.query})
    return NormalizedRequest.model_validate(final_state)
