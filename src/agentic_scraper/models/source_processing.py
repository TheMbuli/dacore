"""Contracts for deterministic search-result processing."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, Field, HttpUrl, model_validator

from agentic_scraper.models.common import ContractModel, NonEmptyText
from agentic_scraper.models.discovery import DiscoverySourceType

NonNegativeInt = Annotated[int, Field(ge=0)]


class SourceTypeStatus(StrEnum):
    """Confidence available without fetching source content."""

    INFERRED = "inferred"
    UNKNOWN = "unknown"


class SourceRejectionReason(StrEnum):
    """Deterministic reasons why one search result is not admissible."""

    INVALID_URL = "invalid_url"
    RESTRICTED_HOST = "restricted_host"
    EXCLUDED_DOMAIN = "excluded_domain"
    REQUIRED_DOMAIN_MISMATCH = "required_domain_mismatch"
    SOURCE_LIMIT = "source_limit"


class SourceTypeClassification(ContractModel):
    """Preliminary technical type inferred without network confirmation."""

    source_type: DiscoverySourceType
    status: SourceTypeStatus
    evidence: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_status(self) -> "SourceTypeClassification":
        """Keep unknown and inferred classifications semantically distinct."""
        if self.status is SourceTypeStatus.UNKNOWN and (
            self.source_type is not DiscoverySourceType.UNKNOWN or self.evidence is not None
        ):
            msg = "unknown classification requires unknown source type and no evidence"
            raise ValueError(msg)
        if self.status is SourceTypeStatus.INFERRED and (
            self.source_type is DiscoverySourceType.UNKNOWN or self.evidence is None
        ):
            msg = "inferred classification requires a source type and evidence"
            raise ValueError(msg)
        return self


class SourceProvenance(ContractModel):
    """One search occurrence retained on a processed source candidate."""

    result_id: UUID
    query_id: UUID
    provider: NonEmptyText
    rank: Annotated[int, Field(gt=0)]
    original_url: HttpUrl
    published_at: AwareDatetime | None = None
    retrieved_at: AwareDatetime


class SourceCandidate(ContractModel):
    """Unique normalized source ready for future evaluation."""

    source_id: UUID
    url: HttpUrl
    normalized_url: HttpUrl
    title: NonEmptyText
    description: NonEmptyText | None = None
    classification: SourceTypeClassification
    provenance: Annotated[tuple[SourceProvenance, ...], Field(min_length=1)]
    matches_preferred_domain: bool = False
    discovered_at: AwareDatetime

    @model_validator(mode="after")
    def validate_provenance(self) -> "SourceCandidate":
        """Require unique provenance records and a coherent discovery timestamp."""
        result_ids = [entry.result_id for entry in self.provenance]
        if len(result_ids) != len(set(result_ids)):
            msg = "candidate provenance result identifiers must be unique"
            raise ValueError(msg)
        if self.discovered_at != min(entry.retrieved_at for entry in self.provenance):
            msg = "discovered_at must equal the earliest provenance retrieval time"
            raise ValueError(msg)
        return self


class RejectedSource(ContractModel):
    """One search result rejected by deterministic processing."""

    result_id: UUID
    query_id: UUID
    provider: NonEmptyText
    url: NonEmptyText
    reason: SourceRejectionReason
    message: NonEmptyText


class SourceProcessingResult(ContractModel):
    """Validated aggregate output of deterministic source processing."""

    request_id: UUID
    candidates: tuple[SourceCandidate, ...] = ()
    rejected: tuple[RejectedSource, ...] = ()
    received_count: NonNegativeInt
    duplicate_count: NonNegativeInt
    kept_count: NonNegativeInt
    rejected_count: NonNegativeInt
    warnings: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def validate_statistics_and_identifiers(self) -> "SourceProcessingResult":
        """Require coherent counts and globally unique processed result identifiers."""
        if self.kept_count != len(self.candidates):
            msg = "kept_count must equal the number of candidates"
            raise ValueError(msg)
        if self.rejected_count != len(self.rejected):
            msg = "rejected_count must equal the number of rejected results"
            raise ValueError(msg)
        provenance_count = sum(len(candidate.provenance) for candidate in self.candidates)
        expected_duplicates = provenance_count - len(self.candidates)
        if self.duplicate_count != expected_duplicates:
            msg = "duplicate_count must equal merged candidate occurrences"
            raise ValueError(msg)
        if self.received_count != provenance_count + len(self.rejected):
            msg = "received_count must equal retained provenance plus rejected results"
            raise ValueError(msg)

        normalized_urls = [str(candidate.normalized_url) for candidate in self.candidates]
        if len(normalized_urls) != len(set(normalized_urls)):
            msg = "candidate normalized URLs must be unique"
            raise ValueError(msg)
        result_ids = [
            entry.result_id for candidate in self.candidates for entry in candidate.provenance
        ] + [rejected.result_id for rejected in self.rejected]
        if len(result_ids) != len(set(result_ids)):
            msg = "processed result identifiers must be unique"
            raise ValueError(msg)
        return self
