"""Tests for provider-independent source discovery contracts."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from pydantic import ValidationError

from agentic_scraper.models.discovery import (
    DiscoveredSource,
    DiscoveryResult,
    DiscoverySourceType,
    DiscoveryStatus,
    SearchQuery,
    SearchResult,
    SourceAssessment,
    SourcePriority,
)
from agentic_scraper.models.planning import PlanReady

REQUEST_ID = UUID("12345678-1234-5678-1234-567812345678")
QUERY_ID = UUID("22345678-1234-5678-1234-567812345678")
SECOND_QUERY_ID = UUID("32345678-1234-5678-1234-567812345678")
RESULT_ID = UUID("42345678-1234-5678-1234-567812345678")
SECOND_RESULT_ID = UUID("52345678-1234-5678-1234-567812345678")
SOURCE_ID = UUID("62345678-1234-5678-1234-567812345678")
STARTED_AT = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
RETRIEVED_AT = STARTED_AT + timedelta(minutes=1)
COMPLETED_AT = STARTED_AT + timedelta(minutes=5)
MAX_RESULTS = 20
NAIVE_RETRIEVED_AT = datetime(2026, 1, 1, 10, 0)  # noqa: DTZ001 - Invalid test input.


def make_query(
    query_id: UUID = QUERY_ID,
    query: str = "Lubumbashi public transport operators",
) -> SearchQuery:
    """Build a deterministic search query."""
    return SearchQuery(
        query_id=query_id,
        query=query,
        language="fr-CD",
        geographic_scope=("Lubumbashi",),
        preferred_domains=("gouv.cd",),
        excluded_domains=("example.com",),
        max_results=MAX_RESULTS,
    )


def make_result(
    result_id: UUID = RESULT_ID,
    query_id: UUID = QUERY_ID,
    url: str = "https://transport.example.org/operators",
) -> SearchResult:
    """Build a deterministic normalized search result."""
    return SearchResult(
        result_id=result_id,
        query_id=query_id,
        title="Transport operators",
        url=url,
        description=None,
        rank=1,
        provider="test-provider",
        published_at=None,
        retrieved_at=RETRIEVED_AT,
    )


def make_assessment() -> SourceAssessment:
    """Build a deterministic evaluated-source record."""
    return SourceAssessment(
        relevance_score=92.0,
        authority_score=80.0,
        freshness_score=75.0,
        assessment_reason="The source directly lists operators and identifies its publisher.",
        warnings=("Publication date unavailable.",),
        assessed_at=STARTED_AT + timedelta(minutes=3),
    )


def make_source(
    *,
    discovery_queries: tuple[UUID, ...] = (QUERY_ID,),
    search_result_ids: tuple[UUID, ...] = (RESULT_ID,),
    assessment: SourceAssessment | None = None,
) -> DiscoveredSource:
    """Build a deterministic selected source."""
    return DiscoveredSource(
        source_id=SOURCE_ID,
        url="https://transport.example.org/operators",
        canonical_url="https://transport.example.org/operators",
        title="Transport operators",
        description=None,
        source_type=DiscoverySourceType.HTML_PAGE,
        discovery_queries=discovery_queries,
        search_result_ids=search_result_ids,
        assessment=assessment,
        priority=SourcePriority.HIGH,
        discovered_at=STARTED_AT + timedelta(minutes=2),
    )


def make_discovery_result(
    *,
    status: DiscoveryStatus = DiscoveryStatus.COMPLETED,
    sources: tuple[DiscoveredSource, ...] | None = None,
    executed_queries: tuple[SearchQuery, ...] | None = None,
    search_results: tuple[SearchResult, ...] | None = None,
    errors: tuple[str, ...] = (),
) -> DiscoveryResult:
    """Build a deterministic terminal discovery result."""
    return DiscoveryResult(
        request_id=REQUEST_ID,
        sources=(make_source(),) if sources is None else sources,
        executed_queries=(make_query(),) if executed_queries is None else executed_queries,
        search_results=(make_result(),) if search_results is None else search_results,
        status=status,
        warnings=(),
        errors=errors,
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
    )


def test_search_query_accepts_provider_neutral_filters() -> None:
    """A query should retain normalized routing hints without provider metadata."""
    query = make_query()

    assert query.preferred_domains == ("gouv.cd",)
    assert query.max_results == MAX_RESULTS
    assert "provider" not in SearchQuery.model_json_schema()["properties"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"query": "  "}, "string_too_short"),
        ({"max_results": 0}, "greater_than"),
        ({"preferred_domains": ("https://gouv.cd/path",)}, "string_pattern_mismatch"),
        (
            {"preferred_domains": ("gouv.cd",), "excluded_domains": ("gouv.cd",)},
            "both preferred and excluded",
        ),
        ({"preferred_domains": ("gouv.cd", "gouv.cd")}, "must not contain duplicates"),
        ({"excluded_domains": ("example.com", "example.com")}, "must not contain duplicates"),
    ],
)
def test_search_query_rejects_invalid_values(changes: dict[str, object], message: str) -> None:
    """Empty queries, invalid limits, and contradictory domains should fail validation."""
    values = {
        "query_id": QUERY_ID,
        "query": "operators",
        "max_results": 10,
        **changes,
    }

    with pytest.raises(ValidationError, match=message):
        SearchQuery.model_validate(values)


def test_search_result_preserves_missing_optional_metadata() -> None:
    """Unavailable descriptions and publication dates should remain absent."""
    result = make_result()

    assert result.description is None
    assert result.published_at is None


@pytest.mark.parametrize(
    "changes",
    [
        {"url": "ftp://example.org/file.csv"},
        {"rank": 0},
        {"retrieved_at": NAIVE_RETRIEVED_AT},
        {"published_at": RETRIEVED_AT + timedelta(seconds=1)},
    ],
)
def test_search_result_rejects_invalid_url_rank_and_dates(changes: dict[str, object]) -> None:
    """Results should require HTTP(S), a positive rank, and coherent aware timestamps."""
    values = {
        "query_id": QUERY_ID,
        "title": "A result",
        "url": "https://example.org/result",
        "rank": 1,
        "provider": "provider",
        "retrieved_at": RETRIEVED_AT,
        **changes,
    }

    with pytest.raises(ValidationError):
        SearchResult.model_validate(values)


def test_source_assessment_uses_bounded_non_probability_scores() -> None:
    """Zero is a valid assessed score while out-of-range scores are rejected."""
    assessment = SourceAssessment(
        relevance_score=0,
        authority_score=0,
        freshness_score=0,
        assessment_reason="The source was evaluated but did not meet the criteria.",
        assessed_at=RETRIEVED_AT,
    )

    assert assessment.relevance_score == 0
    with pytest.raises(ValidationError):
        SourceAssessment.model_validate(
            {
                **assessment.model_dump(),
                "authority_score": 100.1,
            }
        )


def test_discovered_source_distinguishes_unknown_type_and_unassessed_state() -> None:
    """Unknown format and missing assessment should be represented explicitly."""
    source = DiscoveredSource(
        url="https://example.org/data",
        discovery_queries=(QUERY_ID,),
        search_result_ids=(RESULT_ID,),
        discovered_at=RETRIEVED_AT,
    )

    assert source.source_type is DiscoverySourceType.UNKNOWN
    assert source.assessment is None
    assert source.priority is SourcePriority.NORMAL


def test_discovered_source_rejects_duplicate_or_early_provenance() -> None:
    """Source provenance must be unique and assessments cannot predate discovery."""
    with pytest.raises(ValidationError, match="discovery_queries must not contain duplicates"):
        make_source(discovery_queries=(QUERY_ID, QUERY_ID))
    with pytest.raises(ValidationError, match="search_result_ids must not contain duplicates"):
        make_source(search_result_ids=(RESULT_ID, RESULT_ID))
    early_assessment = make_assessment().model_copy(
        update={"assessed_at": STARTED_AT + timedelta(minutes=1)}
    )
    with pytest.raises(ValidationError, match="assessed_at must be"):
        make_source(assessment=early_assessment)


@pytest.mark.parametrize(
    ("status", "sources", "queries", "results", "errors"),
    [
        (DiscoveryStatus.COMPLETED, None, None, None, ()),
        (DiscoveryStatus.PARTIAL, None, None, None, ("One provider timed out.",)),
        (DiscoveryStatus.NO_RESULTS, (), None, (), ()),
        (DiscoveryStatus.FAILED, (), (), (), ("Discovery could not start.",)),
    ],
)
def test_discovery_result_supports_every_terminal_status(
    status: DiscoveryStatus,
    sources: tuple[DiscoveredSource, ...] | None,
    queries: tuple[SearchQuery, ...] | None,
    results: tuple[SearchResult, ...] | None,
    errors: tuple[str, ...],
) -> None:
    """Complete, partial, empty, and failed outcomes should be representable."""
    discovery = make_discovery_result(
        status=status,
        sources=sources,
        executed_queries=queries,
        search_results=results,
        errors=errors,
    )

    assert discovery.status is status


@pytest.mark.parametrize(
    ("status", "sources", "queries", "errors", "message"),
    [
        (DiscoveryStatus.COMPLETED, (), None, (), "completed discovery"),
        (DiscoveryStatus.PARTIAL, None, None, (), "partial discovery"),
        (DiscoveryStatus.NO_RESULTS, (), (), (), "at least one executed query"),
        (DiscoveryStatus.FAILED, (), (), (), "failed discovery"),
    ],
)
def test_discovery_result_rejects_incoherent_statuses(
    status: DiscoveryStatus,
    sources: tuple[DiscoveredSource, ...] | None,
    queries: tuple[SearchQuery, ...] | None,
    errors: tuple[str, ...],
    message: str,
) -> None:
    """Terminal status must agree with selected sources and reported errors."""
    with pytest.raises(ValidationError, match=message):
        make_discovery_result(
            status=status,
            sources=sources,
            executed_queries=queries,
            search_results=() if sources == () else None,
            errors=errors,
        )


def test_discovery_result_preserves_multi_query_provenance() -> None:
    """One selected source may retain results from multiple executed queries."""
    queries = (make_query(), make_query(SECOND_QUERY_ID, "DRC transport operator list"))
    results = (make_result(), make_result(SECOND_RESULT_ID, SECOND_QUERY_ID))
    source = make_source(
        discovery_queries=(QUERY_ID, SECOND_QUERY_ID),
        search_result_ids=(RESULT_ID, SECOND_RESULT_ID),
        assessment=make_assessment(),
    )

    discovery = make_discovery_result(
        sources=(source,), executed_queries=queries, search_results=results
    )

    assert discovery.sources[0].discovery_queries == (QUERY_ID, SECOND_QUERY_ID)
    assert discovery.sources[0].search_result_ids == (RESULT_ID, SECOND_RESULT_ID)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"completed_at": STARTED_AT - timedelta(seconds=1)}, "completed_at"),
        (
            {"search_results": (make_result(query_id=SECOND_QUERY_ID),)},
            "unknown query_id",
        ),
        (
            {"sources": (make_source(search_result_ids=(SECOND_RESULT_ID,)),)},
            "unknown result identifiers",
        ),
        (
            {
                "executed_queries": (
                    make_query(),
                    make_query(SECOND_QUERY_ID, "second query"),
                ),
                "search_results": (make_result(query_id=SECOND_QUERY_ID),),
            },
            "missing its discovery query",
        ),
    ],
)
def test_discovery_result_rejects_broken_relations(
    changes: dict[str, object], message: str
) -> None:
    """Every result and source reference must resolve through its exact query."""
    values = {
        "request_id": REQUEST_ID,
        "sources": (make_source(),),
        "executed_queries": (make_query(),),
        "search_results": (make_result(),),
        "status": DiscoveryStatus.COMPLETED,
        "started_at": STARTED_AT,
        "completed_at": COMPLETED_AT,
        **changes,
    }

    with pytest.raises(ValidationError, match=message):
        DiscoveryResult.model_validate(values)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"executed_queries": (make_query(), make_query())},
            "query identifiers must be unique",
        ),
        (
            {"search_results": (make_result(), make_result())},
            "result identifiers must be unique",
        ),
        (
            {"sources": (make_source(), make_source())},
            "source identifiers must be unique",
        ),
        (
            {
                "sources": (
                    make_source(),
                    make_source().model_copy(
                        update={
                            "source_id": UUID("72345678-1234-5678-1234-567812345678"),
                        }
                    ),
                )
            },
            "unique canonical locations",
        ),
        (
            {"sources": (make_source(discovery_queries=(SECOND_QUERY_ID,)),)},
            "unknown query identifiers",
        ),
    ],
)
def test_discovery_result_rejects_duplicate_identifiers_and_locations(
    changes: dict[str, object], message: str
) -> None:
    """Aggregate identifiers and canonical locations must remain unambiguous."""
    values = {
        "request_id": REQUEST_ID,
        "sources": (make_source(),),
        "executed_queries": (make_query(),),
        "search_results": (make_result(),),
        "status": DiscoveryStatus.COMPLETED,
        "started_at": STARTED_AT,
        "completed_at": COMPLETED_AT,
        **changes,
    }

    with pytest.raises(ValidationError, match=message):
        DiscoveryResult.model_validate(values)


@pytest.mark.parametrize(
    ("status", "sources", "errors", "message"),
    [
        (DiscoveryStatus.NO_RESULTS, (make_source(),), (), "no-results discovery"),
        (DiscoveryStatus.NO_RESULTS, (), ("Unexpected error.",), "no-results discovery"),
        (DiscoveryStatus.FAILED, (make_source(),), ("Failure.",), "failed discovery"),
    ],
)
def test_discovery_result_rejects_sources_or_errors_for_wrong_status(
    status: DiscoveryStatus,
    sources: tuple[DiscoveredSource, ...],
    errors: tuple[str, ...],
    message: str,
) -> None:
    """Empty and failed outcomes must not contradict their source and error payloads."""
    with pytest.raises(ValidationError, match=message):
        make_discovery_result(status=status, sources=sources, errors=errors)


def test_discovery_result_round_trips_json_and_generates_schema() -> None:
    """Discovery contracts should survive JSON transport and publish nested schema."""
    discovery = make_discovery_result(sources=(make_source(assessment=make_assessment()),))

    restored = DiscoveryResult.model_validate_json(discovery.model_dump_json())
    schema = DiscoveryResult.model_json_schema()

    assert restored == discovery
    assert "DiscoveredSource" in schema["$defs"]
    assert "SearchQuery" in schema["$defs"]


def test_discovery_result_correlates_with_existing_collection_plan(plan_ready: PlanReady) -> None:
    """A discovery result should preserve the CollectionPlan request identity and query text."""
    plan = plan_ready.plan
    query = make_query(query=plan.search_strategy.queries[0])
    discovery = make_discovery_result(executed_queries=(query,))

    assert discovery.request_id == plan.request_id
    assert discovery.executed_queries[0].query == plan.search_strategy.queries[0]
