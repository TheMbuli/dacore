"""Shared primitives for provider-independent domain contracts."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonEmptyTextList = Annotated[tuple[NonEmptyText, ...], Field(min_length=1)]
PositiveInt = Annotated[int, Field(gt=0)]
LanguageCode = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$"),
]
DomainName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        max_length=253,
        pattern=(
            r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
            r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
        ),
    ),
]


class ContractModel(BaseModel):
    """Provide strict field names and immutable values for domain contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")
