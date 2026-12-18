"""Dataset request input and normalization models."""

from typing import Annotated
from uuid import UUID, uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, field_validator

NonEmptyQuery = Annotated[str, StringConstraints(min_length=1, max_length=10_000)]
LanguageCode = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$"),
]


class DatasetRequest(BaseModel):
    """A user's natural-language dataset request."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    request_id: UUID = Field(default_factory=uuid4)
    prompt: NonEmptyQuery = Field(validation_alias=AliasChoices("prompt", "query"))
    language: LanguageCode | None = None
    user_constraints: tuple[NonEmptyQuery, ...] = ()

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value: str) -> str:
        """Reject a prompt made exclusively of whitespace."""
        if not value.strip():
            msg = "prompt must contain non-whitespace characters"
            raise ValueError(msg)
        return value

    @field_validator("user_constraints")
    @classmethod
    def reject_blank_constraints(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """Reject blank user constraints."""
        if any(not value.strip() for value in values):
            msg = "user constraints must contain non-whitespace characters"
            raise ValueError(msg)
        return values

    @property
    def query(self) -> str:
        """Expose the legacy query name used by the normalization workflow."""
        return self.prompt


class NormalizedRequest(BaseModel):
    """Structured output produced by the normalization workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_query: NonEmptyQuery
    normalized_query: NonEmptyQuery
