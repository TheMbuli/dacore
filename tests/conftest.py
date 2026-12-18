"""Shared pytest fixtures."""

from datetime import date
from uuid import UUID

import pytest

from agentic_scraper.models.planning import (
    ClarificationRequest,
    ClarificationRequired,
    CollectionConstraints,
    CollectionPlan,
    DatasetSchema,
    DataType,
    FieldDefinition,
    OperationalLimits,
    PlanReady,
    SearchStrategy,
    SourceType,
    TemporalScope,
    UserCollectionConstraints,
)
from agentic_scraper.models.requests import DatasetRequest

REQUEST_ID = UUID("12345678-1234-5678-1234-567812345678")


@pytest.fixture
def dataset_request() -> DatasetRequest:
    """Return a representative dataset request."""
    return DatasetRequest(
        request_id=REQUEST_ID,
        prompt="  Find   public transport data\nfor Lubumbashi.  ",
        language="en",
    )


@pytest.fixture
def plan_ready() -> PlanReady:
    """Return a complete valid planning result."""
    return PlanReady(
        status="plan_ready",
        plan=CollectionPlan(
            request_id=REQUEST_ID,
            objective="Build a dataset of public transport operators in Lubumbashi.",
            dataset_schema=DatasetSchema(
                name="public_transport_operators",
                description="Public transport operators serving Lubumbashi.",
                entity_type="transport operator",
                fields=(
                    FieldDefinition(
                        name="name",
                        description="Operator name.",
                        data_type=DataType.STRING,
                        required=True,
                        nullable=False,
                    ),
                    FieldDefinition(
                        name="website",
                        description="Official operator website.",
                        data_type=DataType.URL,
                        required=False,
                        nullable=True,
                    ),
                ),
                unique_keys=("name",),
            ),
            search_strategy=SearchStrategy(
                queries=("Lubumbashi public transport operators",),
                preferred_source_types=(SourceType.OFFICIAL, SourceType.GOVERNMENT),
                preferred_domains=("gouv.cd",),
                geographic_scope=("Lubumbashi", "Democratic Republic of the Congo"),
                temporal_scope=TemporalScope(start_date=date(2020, 1, 1)),
                languages=("en", "fr"),
            ),
            collection_constraints=CollectionConstraints(
                user=UserCollectionConstraints(
                    inclusion_criteria=("Currently operating in Lubumbashi",),
                    exclusion_criteria=("Freight-only operators",),
                ),
                operational=OperationalLimits(max_sources=20, max_pages=100),
            ),
            assumptions=("Both public and private operators are in scope.",),
            quality_requirements=("Retain a source URL for every record.",),
        ),
    )


@pytest.fixture
def clarification_required() -> ClarificationRequired:
    """Return a valid clarification result."""
    return ClarificationRequired(
        status="clarification_required",
        clarification=ClarificationRequest(
            request_id=REQUEST_ID,
            questions=("Which country or region should the dataset cover?",),
            missing_information=("geographic scope",),
            reason="The entity name is shared across multiple countries.",
        ),
    )
