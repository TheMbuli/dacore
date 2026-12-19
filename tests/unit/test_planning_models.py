"""Tests for provider-independent planning contracts."""

from datetime import date
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError

from agentic_scraper.models.planning import (
    CollectionConstraints,
    DatasetSchema,
    DataType,
    FieldDefinition,
    OperationalLimits,
    PlanningResult,
    PlanReady,
    SearchStrategy,
    TemporalScope,
    UserCollectionConstraints,
)


def make_field(name: str = "name") -> FieldDefinition:
    """Build a minimal field definition for validation tests."""
    return FieldDefinition(
        name=name,
        description="Entity name.",
        data_type=DataType.STRING,
        required=True,
        nullable=False,
    )


def test_plan_round_trips_through_json_and_exposes_discriminator_schema(
    plan_ready: PlanReady,
) -> None:
    """A complete nested plan should serialize, deserialize, and publish JSON Schema."""
    adapter: TypeAdapter[PlanningResult] = TypeAdapter(cast("type[PlanningResult]", PlanningResult))

    restored = adapter.validate_json(adapter.dump_json(plan_ready))
    schema = adapter.json_schema()

    assert restored == plan_ready
    assert schema["discriminator"]["propertyName"] == "status"


@pytest.mark.parametrize("value", [0, -1])
def test_numeric_limits_must_be_positive(value: int) -> None:
    """User targets and operational limits should reject zero and negative values."""
    with pytest.raises(ValidationError):
        UserCollectionConstraints(target_records=value)
    with pytest.raises(ValidationError):
        OperationalLimits(max_sources=value)


def test_collection_constraints_keep_user_and_operational_limits_separate() -> None:
    """Functional and system constraints should remain distinct after serialization."""
    constraints = CollectionConstraints(
        user=UserCollectionConstraints(target_records=25),
        operational=OperationalLimits(max_pages=50),
    )

    assert constraints.model_dump() == {
        "user": {
            "target_records": 25,
            "inclusion_criteria": (),
            "exclusion_criteria": (),
            "required_domains": (),
            "excluded_domains": (),
        },
        "operational": {"max_sources": None, "max_pages": 50},
    }


def test_dataset_schema_rejects_duplicate_field_names() -> None:
    """Field identifiers should be unique within a schema."""
    with pytest.raises(ValidationError, match="field names must be unique"):
        DatasetSchema(
            name="entities",
            description="Entity records.",
            entity_type="entity",
            fields=(make_field(), make_field()),
        )


def test_dataset_schema_rejects_duplicate_and_unknown_unique_keys() -> None:
    """Unique keys should be unique and reference declared fields."""
    with pytest.raises(ValidationError, match="must not contain duplicates"):
        DatasetSchema(
            name="entities",
            description="Entity records.",
            entity_type="entity",
            fields=(make_field(),),
            unique_keys=("name", "name"),
        )
    with pytest.raises(ValidationError, match="unknown fields: identifier"):
        DatasetSchema(
            name="entities",
            description="Entity records.",
            entity_type="entity",
            fields=(make_field(),),
            unique_keys=("identifier",),
        )


def test_temporal_scope_requires_consistent_boundaries() -> None:
    """Temporal scopes should be meaningful and chronologically ordered."""
    with pytest.raises(ValidationError, match="at least one temporal boundary"):
        TemporalScope()
    with pytest.raises(ValidationError, match="start_date must be"):
        TemporalScope(start_date=date(2025, 1, 1), end_date=date(2024, 1, 1))


def test_search_strategy_rejects_empty_queries() -> None:
    """Discovery cannot proceed without at least one non-empty query."""
    with pytest.raises(ValidationError):
        SearchStrategy(queries=())
    with pytest.raises(ValidationError):
        SearchStrategy(queries=("   ",))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"required_domains": ("example.org", "example.org")}, "required_domains"),
        ({"excluded_domains": ("example.org", "example.org")}, "excluded_domains"),
        (
            {
                "required_domains": ("example.org",),
                "excluded_domains": ("example.org",),
            },
            "both required and excluded",
        ),
    ],
)
def test_user_constraints_reject_invalid_domain_rules(
    kwargs: dict[str, object], message: str
) -> None:
    """Required and excluded domains should be unique and non-contradictory."""
    with pytest.raises(ValidationError, match=message):
        UserCollectionConstraints.model_validate(kwargs)


def test_field_definition_rejects_unsupported_type_and_invalid_name() -> None:
    """Fields should use supported logical types and stable identifiers."""
    with pytest.raises(ValidationError):
        FieldDefinition.model_validate(
            {
                "name": "Display Name",
                "description": "Name.",
                "data_type": "object",
                "required": True,
                "nullable": False,
            }
        )
