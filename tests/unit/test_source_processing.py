"""Tests for deterministic source validation, normalization, and deduplication."""

import logging
from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import UUID

import pytest
from pydantic import HttpUrl, ValidationError

from agentic_scraper.models.discovery import DiscoverySourceType, SearchResult
from agentic_scraper.models.planning import (
    CollectionConstraints,
    CollectionPlan,
    OperationalLimits,
    PlanReady,
    UserCollectionConstraints,
)
from agentic_scraper.models.source_processing import (
    SourceCandidate,
    SourceProcessingResult,
    SourceRejectionReason,
    SourceTypeClassification,
    SourceTypeStatus,
)
from agentic_scraper.services.source_processing import (
    InvalidSourceUrlError,
    SourceProcessingError,
    SourceProcessor,
    normalize_source_url,
)

QUERY_ID = UUID("12345678-1234-5678-1234-567812345678")
SECOND_QUERY_ID = UUID("22345678-1234-5678-1234-567812345678")
BASE_RESULT_ID = UUID("32345678-1234-5678-1234-567812345678")
RETRIEVED_AT = datetime(2026, 1, 2, 10, 0, tzinfo=UTC)
TWO_SOURCES = 2
UNAPPLIED_CRITERIA_WARNING_COUNT = 2


def make_result(  # noqa: PLR0913 - Flexible domain fixture keeps test scenarios explicit.
    *,
    result_id: UUID = BASE_RESULT_ID,
    query_id: UUID = QUERY_ID,
    url: str = "https://example.org/data",
    title: str = "Example data",
    description: str | None = None,
    provider: str = "provider-a",
    rank: int = 1,
    retrieved_at: datetime = RETRIEVED_AT,
) -> SearchResult:
    """Build one deterministic provider result."""
    return SearchResult(
        result_id=result_id,
        query_id=query_id,
        title=title,
        url=url,
        description=description,
        rank=rank,
        provider=provider,
        retrieved_at=retrieved_at,
    )


def make_plan(
    base: CollectionPlan,
    *,
    required_domains: tuple[str, ...] = (),
    excluded_domains: tuple[str, ...] = (),
    max_sources: int | None = None,
    preferred_domains: tuple[str, ...] | None = None,
) -> CollectionPlan:
    """Copy the shared plan with explicit processing constraints."""
    user = UserCollectionConstraints(
        inclusion_criteria=base.collection_constraints.user.inclusion_criteria,
        exclusion_criteria=base.collection_constraints.user.exclusion_criteria,
        required_domains=required_domains,
        excluded_domains=excluded_domains,
    )
    strategy = base.search_strategy.model_copy(
        update={
            "preferred_domains": (
                base.search_strategy.preferred_domains
                if preferred_domains is None
                else preferred_domains
            )
        }
    )
    return base.model_copy(
        update={
            "search_strategy": strategy,
            "collection_constraints": CollectionConstraints(
                user=user,
                operational=OperationalLimits(max_sources=max_sources),
            ),
        }
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "HTTPS://ExAmPle.ORG:443/a/%7e?utm_source=mail&id=7#route",
            "https://example.org/a/~?id=7#route",
        ),
        ("http://example.org:80/path/", "http://example.org/path/"),
        ("https://example.org:8443/path", "https://example.org:8443/path"),
        (
            "https://münich.example/straße",
            "https://xn--mnich-kva.example/stra%C3%9Fe",
        ),
        (
            "https://example.org/items?page=2&cursor=a%2fb&utm_campaign=test#app/state",
            "https://example.org/items?page=2&cursor=a%2Fb#app/state",
        ),
    ],
)
def test_url_normalization_is_conservative_and_idempotent(url: str, expected: str) -> None:
    """Normalization should remove noise while retaining functional URL distinctions."""
    normalized = normalize_source_url(url)

    assert normalized == expected
    assert normalize_source_url(normalized) == normalized


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("ftp://example.org/file.csv", SourceRejectionReason.INVALID_URL),
        ("https:///missing-host", SourceRejectionReason.INVALID_URL),
        ("https://user:secret@example.org/data", SourceRejectionReason.INVALID_URL),
        ("https://localhost/data", SourceRejectionReason.RESTRICTED_HOST),
        ("https://127.0.0.1/data", SourceRejectionReason.RESTRICTED_HOST),
        ("https://example.org/bad%zz", SourceRejectionReason.INVALID_URL),
        ("https://singlelabel/path", SourceRejectionReason.INVALID_URL),
        ("https://example.org/a path", SourceRejectionReason.INVALID_URL),
    ],
)
def test_url_validation_rejects_invalid_or_statically_restricted_values(
    url: str,
    reason: SourceRejectionReason,
) -> None:
    """Unsafe schemes, malformed hosts, credentials, and local targets should fail."""
    with pytest.raises(InvalidSourceUrlError) as caught:
        normalize_source_url(url)

    assert caught.value.reason is reason
    assert "secret" not in str(caught.value)


def test_processor_filters_required_and_excluded_domains_on_label_boundaries(
    plan_ready: PlanReady,
) -> None:
    """Domain rules should include subdomains without matching lookalike domains."""
    plan = make_plan(
        plan_ready.plan,
        required_domains=("example.org",),
        excluded_domains=("blocked.example.org",),
    )
    results = (
        make_result(url="https://data.example.org/allowed"),
        make_result(
            result_id=UUID("42345678-1234-5678-1234-567812345678"),
            url="https://blocked.example.org/data",
        ),
        make_result(
            result_id=UUID("52345678-1234-5678-1234-567812345678"),
            url="https://malicious-example.org/data",
        ),
    )

    processed = SourceProcessor().process(results, plan)

    assert [str(candidate.normalized_url) for candidate in processed.candidates] == [
        "https://data.example.org/allowed"
    ]
    assert {item.reason for item in processed.rejected} == {
        SourceRejectionReason.EXCLUDED_DOMAIN,
        SourceRejectionReason.REQUIRED_DOMAIN_MISMATCH,
    }


def test_preferred_domains_prioritize_without_filtering(plan_ready: PlanReady) -> None:
    """A preference should affect source-limit ordering but never admission by itself."""
    plan_without_limit = make_plan(
        plan_ready.plan,
        preferred_domains=("preferred.example",),
    )
    ordinary = make_result(url="https://ordinary.example/data", rank=1)
    preferred = make_result(
        result_id=UUID("42345678-1234-5678-1234-567812345678"),
        url="https://sub.preferred.example/data",
        rank=5,
    )

    all_sources = SourceProcessor().process((ordinary, preferred), plan_without_limit)
    limited = SourceProcessor().process(
        (ordinary, preferred),
        make_plan(
            plan_ready.plan,
            preferred_domains=("preferred.example",),
            max_sources=1,
        ),
    )

    assert all_sources.kept_count == TWO_SOURCES
    assert all_sources.candidates[0].matches_preferred_domain is True
    assert limited.kept_count == 1
    assert limited.candidates[0].matches_preferred_domain is True
    assert limited.rejected[0].reason is SourceRejectionReason.SOURCE_LIMIT


def test_deduplication_merges_cross_query_and_cross_provider_provenance(
    plan_ready: PlanReady,
) -> None:
    """Normalized duplicates should merge metadata without losing any search occurrence."""
    first = make_result(
        url="https://EXAMPLE.org:443/report.pdf?utm_source=one&id=7",
        title="Primary title",
        description="Short.",
        provider="brave",
        rank=2,
    )
    second = make_result(
        result_id=UUID("42345678-1234-5678-1234-567812345678"),
        query_id=SECOND_QUERY_ID,
        url="https://example.org/report.pdf?id=7&utm_campaign=two",
        title="Higher-ranked title",
        description="A longer and more informative description.",
        provider="other-provider",
        rank=1,
        retrieved_at=RETRIEVED_AT + timedelta(minutes=1),
    )

    processed = SourceProcessor().process((first, second), make_plan(plan_ready.plan))
    candidate = processed.candidates[0]

    assert processed.kept_count == 1
    assert processed.duplicate_count == 1
    assert candidate.title == "Higher-ranked title"
    assert candidate.description == "A longer and more informative description."
    assert str(candidate.normalized_url) == "https://example.org/report.pdf?id=7"
    assert candidate.classification.source_type is DiscoverySourceType.PDF_DOCUMENT
    assert candidate.classification.status is SourceTypeStatus.INFERRED
    assert {entry.query_id for entry in candidate.provenance} == {QUERY_ID, SECOND_QUERY_ID}
    assert {entry.provider for entry in candidate.provenance} == {"brave", "other-provider"}
    assert {entry.rank for entry in candidate.provenance} == {1, 2}
    assert {str(entry.original_url) for entry in candidate.provenance} == {
        "https://example.org/report.pdf?utm_source=one&id=7",
        "https://example.org/report.pdf?id=7&utm_campaign=two",
    }
    assert candidate.discovered_at == RETRIEVED_AT


@pytest.mark.parametrize(
    ("url", "source_type"),
    [
        ("https://example.org/page.html", DiscoverySourceType.HTML_PAGE),
        ("https://example.org/report.pdf", DiscoverySourceType.PDF_DOCUMENT),
        ("https://example.org/data.csv", DiscoverySourceType.CSV_FILE),
        ("https://example.org/data.json", DiscoverySourceType.JSON_FILE),
        ("https://example.org/data.xlsx", DiscoverySourceType.SPREADSHEET),
    ],
)
def test_source_type_is_inferred_only_from_clear_extensions(
    plan_ready: PlanReady,
    url: str,
    source_type: DiscoverySourceType,
) -> None:
    """Known resource extensions should produce explicitly inferred classifications."""
    candidate = (
        SourceProcessor().process((make_result(url=url),), make_plan(plan_ready.plan)).candidates[0]
    )

    assert candidate.classification.source_type is source_type
    assert candidate.classification.status is SourceTypeStatus.INFERRED
    assert candidate.classification.evidence is not None


def test_api_word_without_format_evidence_remains_unknown(plan_ready: PlanReady) -> None:
    """An API-looking path alone must not claim a confirmed or inferred API resource."""
    candidate = (
        SourceProcessor()
        .process(
            (make_result(url="https://example.org/api/v1/resources"),),
            make_plan(plan_ready.plan),
        )
        .candidates[0]
    )

    assert candidate.classification.source_type is DiscoverySourceType.UNKNOWN
    assert candidate.classification.status is SourceTypeStatus.UNKNOWN
    assert candidate.classification.evidence is None


def test_processor_rejects_individual_invalid_result_without_failing_batch(
    plan_ready: PlanReady,
) -> None:
    """A defensive URL failure should be reported while valid results continue."""
    invalid = SearchResult.model_construct(
        result_id=UUID("42345678-1234-5678-1234-567812345678"),
        query_id=QUERY_ID,
        title="Invalid",
        url=cast("HttpUrl", "https://user:secret@example.org/data"),
        description=None,
        rank=1,
        provider="provider-a",
        published_at=None,
        retrieved_at=RETRIEVED_AT,
    )

    processed = SourceProcessor().process(
        (make_result(), invalid),
        make_plan(plan_ready.plan),
    )

    assert processed.kept_count == 1
    assert processed.rejected_count == 1
    assert processed.rejected[0].reason is SourceRejectionReason.INVALID_URL
    assert "secret" not in processed.rejected[0].url


def test_processing_logs_counts_and_reason_codes_without_urls(
    plan_ready: PlanReady,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Observability should explain filtering without exposing source locations."""
    plan = make_plan(plan_ready.plan, excluded_domains=("example.org",))

    with caplog.at_level(logging.INFO):
        SourceProcessor().process((make_result(),), plan)

    assert "received=1" in caplog.text
    assert "excluded_domain=1" in caplog.text
    assert "https://example.org" not in caplog.text


def test_empty_processing_result_has_coherent_statistics_and_warnings(
    plan_ready: PlanReady,
) -> None:
    """An empty batch should remain valid and disclose unapplied semantic criteria."""
    processed = SourceProcessor().process((), make_plan(plan_ready.plan))

    assert processed.received_count == 0
    assert processed.kept_count == 0
    assert processed.rejected_count == 0
    assert processed.duplicate_count == 0
    assert len(processed.warnings) == UNAPPLIED_CRITERIA_WARNING_COUNT


def test_processing_is_reproducible_independent_of_input_order(plan_ready: PlanReady) -> None:
    """Stable precedence, identifiers, provenance, and ordering should be reproducible."""
    results = (
        make_result(url="https://example.org/a", rank=2),
        make_result(
            result_id=UUID("42345678-1234-5678-1234-567812345678"),
            query_id=SECOND_QUERY_ID,
            url="https://example.org/a?utm_source=x",
            rank=1,
            provider="provider-b",
        ),
        make_result(
            result_id=UUID("52345678-1234-5678-1234-567812345678"),
            url="https://example.org/b",
        ),
    )
    processor = SourceProcessor()
    plan = make_plan(plan_ready.plan)

    forward = processor.process(results, plan)
    reversed_result = processor.process(reversed(results), plan)

    assert forward == reversed_result


def test_processing_result_round_trips_json_and_validates_statistics(
    plan_ready: PlanReady,
) -> None:
    """Processing output should support transport while rejecting inconsistent counters."""
    processed = SourceProcessor().process((make_result(),), make_plan(plan_ready.plan))

    assert SourceProcessingResult.model_validate_json(processed.model_dump_json()) == processed
    assert "SourceCandidate" in SourceProcessingResult.model_json_schema()["$defs"]
    with pytest.raises(ValidationError, match="kept_count"):
        SourceProcessingResult.model_validate({**processed.model_dump(), "kept_count": 0})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rejected_count": 1}, "rejected_count"),
        ({"duplicate_count": 1}, "duplicate_count"),
        ({"received_count": 2}, "received_count"),
    ],
)
def test_processing_result_rejects_incoherent_statistics(
    plan_ready: PlanReady,
    changes: dict[str, object],
    message: str,
) -> None:
    """Every aggregate counter should be derived from retained output records."""
    processed = SourceProcessor().process((make_result(),), make_plan(plan_ready.plan))

    with pytest.raises(ValidationError, match=message):
        SourceProcessingResult.model_validate({**processed.model_dump(), **changes})


@pytest.mark.parametrize(
    "payload",
    [
        {
            "source_type": DiscoverySourceType.HTML_PAGE,
            "status": SourceTypeStatus.UNKNOWN,
            "evidence": None,
        },
        {
            "source_type": DiscoverySourceType.UNKNOWN,
            "status": SourceTypeStatus.INFERRED,
            "evidence": "extension",
        },
    ],
)
def test_source_type_classification_rejects_incoherent_confidence(
    payload: dict[str, object],
) -> None:
    """Unknown and inferred technical types must remain distinguishable."""
    with pytest.raises(ValidationError):
        SourceTypeClassification.model_validate(payload)


def test_candidate_rejects_duplicate_provenance_and_incoherent_discovery_time(
    plan_ready: PlanReady,
) -> None:
    """Candidate identity and chronology should remain trustworthy after deserialization."""
    candidate = (
        SourceProcessor().process((make_result(),), make_plan(plan_ready.plan)).candidates[0]
    )
    payload = candidate.model_dump()
    provenance = payload["provenance"]
    assert isinstance(provenance, tuple)

    with pytest.raises(ValidationError, match="provenance result identifiers"):
        SourceCandidate.model_validate({**payload, "provenance": provenance * 2})
    with pytest.raises(ValidationError, match="earliest provenance"):
        SourceCandidate.model_validate(
            {**payload, "discovered_at": RETRIEVED_AT + timedelta(seconds=1)}
        )


def test_processor_rejects_duplicate_result_identifiers(plan_ready: PlanReady) -> None:
    """Ambiguous aggregate identity should fail before partial output is produced."""
    duplicated = make_result()

    with pytest.raises(SourceProcessingError, match="unique search result identifiers"):
        SourceProcessor().process((duplicated, duplicated), make_plan(plan_ready.plan))
