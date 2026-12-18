"""Dataset request models."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

NonEmptyQuery = Annotated[str, StringConstraints(min_length=1, max_length=10_000)]


class DatasetRequest(BaseModel):
    """A user's natural-language dataset request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: NonEmptyQuery

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        """Reject input made exclusively of whitespace."""
        if not value.strip():
            msg = "query must contain non-whitespace characters"
            raise ValueError(msg)
        return value


class NormalizedRequest(BaseModel):
    """Structured output produced by the normalization workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_query: NonEmptyQuery
    normalized_query: NonEmptyQuery
