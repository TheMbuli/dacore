"""Deterministic validation, normalization, filtering, and source deduplication."""

import ipaddress
import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, unquote_plus, urlsplit, urlunsplit
from uuid import NAMESPACE_URL, uuid5

from pydantic import HttpUrl, TypeAdapter, ValidationError

from agentic_scraper.models.discovery import DiscoverySourceType, SearchResult
from agentic_scraper.models.planning import CollectionPlan
from agentic_scraper.models.source_processing import (
    RejectedSource,
    SourceCandidate,
    SourceProcessingResult,
    SourceProvenance,
    SourceRejectionReason,
    SourceTypeClassification,
    SourceTypeStatus,
)

_LOGGER = logging.getLogger(__name__)
_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)
_DOMAIN_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_INVALID_PERCENT_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_PERCENT_ESCAPE = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED_CHARACTERS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)
_TRACKING_PARAMETERS = frozenset(
    {
        "dclid",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "utm_campaign",
        "utm_content",
        "utm_medium",
        "utm_source",
        "utm_term",
    }
)
_RESTRICTED_HOSTS = frozenset({"localhost", "localhost.localdomain"})
_RESTRICTED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_PATH_SAFE_CHARACTERS = "/:@!$&'()*+,;=-._~%"
_QUERY_SAFE_CHARACTERS = "/?:@!$'()*+,;=-._~%"
_FRAGMENT_SAFE_CHARACTERS = _QUERY_SAFE_CHARACTERS
_CONTROL_CHARACTER_LIMIT = 32
_HTTP_DEFAULT_PORT = 80
_HTTPS_DEFAULT_PORT = 443
_MINIMUM_DOMAIN_LABELS = 2

_EXTENSION_TYPES = {
    ".csv": DiscoverySourceType.CSV_FILE,
    ".geojson": DiscoverySourceType.JSON_FILE,
    ".gsheet": DiscoverySourceType.SPREADSHEET,
    ".htm": DiscoverySourceType.HTML_PAGE,
    ".html": DiscoverySourceType.HTML_PAGE,
    ".json": DiscoverySourceType.JSON_FILE,
    ".jsonl": DiscoverySourceType.JSON_FILE,
    ".ods": DiscoverySourceType.SPREADSHEET,
    ".pdf": DiscoverySourceType.PDF_DOCUMENT,
    ".tsv": DiscoverySourceType.CSV_FILE,
    ".xhtml": DiscoverySourceType.HTML_PAGE,
    ".xls": DiscoverySourceType.SPREADSHEET,
    ".xlsx": DiscoverySourceType.SPREADSHEET,
}


class SourceProcessingError(RuntimeError):
    """Raised when aggregate input prevents trustworthy source processing."""


class InvalidSourceUrlError(ValueError):
    """Raised when one URL fails deterministic admission checks."""

    def __init__(self, reason: SourceRejectionReason, message: str) -> None:
        """Retain a machine-readable rejection reason without including the URL."""
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class _NormalizedUrl:
    """Validated URL details used internally during processing."""

    value: HttpUrl
    hostname: str


@dataclass(slots=True)
class _SourceGroup:
    """Mutable local accumulator for results sharing one normalized URL."""

    normalized: _NormalizedUrl
    results: list[SearchResult]


def normalize_source_url(value: str | HttpUrl) -> str:
    """Return one conservative, idempotent HTTP(S) URL normalization."""
    return str(_validate_and_normalize_url(str(value)).value)


class SourceProcessor:
    """Transform provider results into unique candidates for future evaluation."""

    def process(
        self,
        results: Iterable[SearchResult],
        plan: CollectionPlan,
    ) -> SourceProcessingResult:
        """Process all results deterministically without network or model access."""
        received = tuple(results)
        self._require_unique_result_ids(received)
        rejected: list[RejectedSource] = []
        groups: dict[str, _SourceGroup] = {}
        constraints = plan.collection_constraints.user

        for result in received:
            try:
                normalized = _validate_and_normalize_url(str(result.url))
            except InvalidSourceUrlError as error:
                rejected.append(self._rejection(result, error.reason, str(error)))
                continue

            if _matches_any_domain(normalized.hostname, constraints.excluded_domains):
                rejected.append(
                    self._rejection(
                        result,
                        SourceRejectionReason.EXCLUDED_DOMAIN,
                        "source domain is explicitly excluded by the collection plan",
                    )
                )
                continue
            if constraints.required_domains and not _matches_any_domain(
                normalized.hostname, constraints.required_domains
            ):
                rejected.append(
                    self._rejection(
                        result,
                        SourceRejectionReason.REQUIRED_DOMAIN_MISMATCH,
                        "source domain does not match a required collection domain",
                    )
                )
                continue

            key = str(normalized.value)
            group = groups.get(key)
            if group is None:
                groups[key] = _SourceGroup(normalized=normalized, results=[result])
            else:
                group.results.append(result)

        candidates = [self._build_candidate(group, plan) for group in groups.values()]
        candidates.sort(key=self._candidate_order)
        source_limit = plan.collection_constraints.operational.max_sources
        if source_limit is not None and len(candidates) > source_limit:
            overflow = candidates[source_limit:]
            candidates = candidates[:source_limit]
            overflow_result_ids = {
                provenance.result_id
                for candidate in overflow
                for provenance in candidate.provenance
            }
            overflow_results = [
                result for result in received if result.result_id in overflow_result_ids
            ]
            rejected.extend(
                self._rejection(
                    result,
                    SourceRejectionReason.SOURCE_LIMIT,
                    "source exceeds the plan operational max_sources limit",
                )
                for result in overflow_results
            )

        rejected.sort(
            key=lambda item: (
                item.reason.value,
                item.provider.casefold(),
                item.result_id.hex,
            )
        )
        provenance_count = sum(len(candidate.provenance) for candidate in candidates)
        warnings = self._processing_warnings(plan)
        processing_result = SourceProcessingResult(
            request_id=plan.request_id,
            candidates=tuple(candidates),
            rejected=tuple(rejected),
            received_count=len(received),
            duplicate_count=provenance_count - len(candidates),
            kept_count=len(candidates),
            rejected_count=len(rejected),
            warnings=warnings,
        )
        rejection_counts = Counter(item.reason.value for item in processing_result.rejected)
        rejection_summary = ",".join(
            f"{reason}={count}" for reason, count in sorted(rejection_counts.items())
        )
        _LOGGER.info(
            "Source processing completed received=%d kept=%d rejected=%d duplicates=%d reasons=%s",
            processing_result.received_count,
            processing_result.kept_count,
            processing_result.rejected_count,
            processing_result.duplicate_count,
            rejection_summary or "none",
        )
        return processing_result

    @staticmethod
    def _require_unique_result_ids(results: tuple[SearchResult, ...]) -> None:
        """Reject ambiguous aggregate input before partial processing begins."""
        result_ids = [result.result_id for result in results]
        if len(result_ids) != len(set(result_ids)):
            msg = "source processing requires unique search result identifiers"
            raise SourceProcessingError(msg)

    @staticmethod
    def _build_candidate(group: _SourceGroup, plan: CollectionPlan) -> SourceCandidate:
        """Merge one normalized URL group using stable metadata precedence rules."""
        ordered_results = sorted(group.results, key=_result_precedence)
        representative = ordered_results[0]
        descriptions = sorted(
            (result.description for result in ordered_results if result.description is not None),
            key=lambda value: (-len(value), value.casefold(), value),
        )
        provenance = tuple(
            SourceProvenance(
                result_id=result.result_id,
                query_id=result.query_id,
                provider=result.provider,
                rank=result.rank,
                original_url=result.url,
                published_at=result.published_at,
                retrieved_at=result.retrieved_at,
            )
            for result in sorted(group.results, key=_provenance_order)
        )
        classification = _classify_source(group.normalized.value)
        preferred = _matches_any_domain(
            group.normalized.hostname,
            plan.search_strategy.preferred_domains,
        )
        normalized_url = str(group.normalized.value)
        return SourceCandidate(
            source_id=uuid5(NAMESPACE_URL, normalized_url),
            url=representative.url,
            normalized_url=group.normalized.value,
            title=representative.title,
            description=descriptions[0] if descriptions else None,
            classification=classification,
            provenance=provenance,
            matches_preferred_domain=preferred,
            discovered_at=min(item.retrieved_at for item in provenance),
        )

    @staticmethod
    def _candidate_order(candidate: SourceCandidate) -> tuple[bool, int, str]:
        """Prioritize preferences and provider rank without converting them into filters."""
        best_rank = min(item.rank for item in candidate.provenance)
        return (not candidate.matches_preferred_domain, best_rank, str(candidate.normalized_url))

    @staticmethod
    def _rejection(
        result: SearchResult,
        reason: SourceRejectionReason,
        message: str,
    ) -> RejectedSource:
        """Create a sanitized rejection record without logging its URL."""
        return RejectedSource(
            result_id=result.result_id,
            query_id=result.query_id,
            provider=result.provider,
            url=_sanitize_url_for_report(str(result.url)),
            reason=reason,
            message=message,
        )

    @staticmethod
    def _processing_warnings(plan: CollectionPlan) -> tuple[str, ...]:
        """Report plan constraints that require semantic evaluation rather than parsing."""
        user = plan.collection_constraints.user
        warnings: list[str] = []
        if user.inclusion_criteria:
            warnings.append(
                "Free-text inclusion criteria were not applied by deterministic source processing."
            )
        if user.exclusion_criteria:
            warnings.append(
                "Free-text exclusion criteria were not applied by deterministic source processing."
            )
        return tuple(warnings)


def _validate_and_normalize_url(value: str) -> _NormalizedUrl:
    """Validate static URL properties and produce a conservative normalized value."""
    if not value or any(
        character.isspace() or ord(character) < _CONTROL_CHARACTER_LIMIT for character in value
    ):
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL contains whitespace or control characters",
        )
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except (UnicodeError, ValueError) as error:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL is malformed",
        ) from error

    scheme = parsed.scheme.casefold()
    if scheme not in {"http", "https"}:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL must use HTTP or HTTPS",
        )
    if parsed.username is not None or parsed.password is not None:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL must not contain embedded credentials",
        )
    if hostname is None:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL must contain a valid domain",
        )

    ascii_hostname = _normalize_hostname(hostname)
    _validate_static_host(ascii_hostname)
    _validate_percent_encoding(parsed.path, parsed.query, parsed.fragment)
    normalized_path = _normalize_url_component(parsed.path, _PATH_SAFE_CHARACTERS)
    normalized_query = _normalize_query(parsed.query)
    normalized_fragment = _normalize_url_component(parsed.fragment, _FRAGMENT_SAFE_CHARACTERS)
    netloc_host = f"[{ascii_hostname}]" if ":" in ascii_hostname else ascii_hostname
    default_port = (scheme == "http" and port == _HTTP_DEFAULT_PORT) or (
        scheme == "https" and port == _HTTPS_DEFAULT_PORT
    )
    normalized_netloc = netloc_host if port is None or default_port else f"{netloc_host}:{port}"
    normalized = urlunsplit(
        (scheme, normalized_netloc, normalized_path, normalized_query, normalized_fragment)
    )
    try:
        validated = _HTTP_URL_ADAPTER.validate_python(normalized)
    except ValidationError as error:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL failed HTTP URL validation",
        ) from error
    return _NormalizedUrl(value=validated, hostname=ascii_hostname)


def _normalize_hostname(hostname: str) -> str:
    """Return a lowercase ASCII hostname while preserving valid IP literals."""
    lowered = hostname.casefold().rstrip(".")
    try:
        return ipaddress.ip_address(lowered).compressed
    except ValueError:
        pass
    try:
        ascii_hostname = lowered.encode("idna").decode("ascii")
    except UnicodeError as error:
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL contains an invalid internationalized domain",
        ) from error
    if ascii_hostname in _RESTRICTED_HOSTS or ascii_hostname.endswith(_RESTRICTED_HOST_SUFFIXES):
        return ascii_hostname
    labels = ascii_hostname.split(".")
    if len(labels) < _MINIMUM_DOMAIN_LABELS or any(
        not _DOMAIN_LABEL.fullmatch(label) for label in labels
    ):
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL contains an invalid domain",
        )
    return ascii_hostname


def _validate_static_host(hostname: str) -> None:
    """Reject literal and named destinations that are statically known to be local."""
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise InvalidSourceUrlError(
            SourceRejectionReason.RESTRICTED_HOST,
            "source URL uses a non-global IP address",
        )
    if hostname in _RESTRICTED_HOSTS or hostname.endswith(_RESTRICTED_HOST_SUFFIXES):
        raise InvalidSourceUrlError(
            SourceRejectionReason.RESTRICTED_HOST,
            "source URL uses a statically restricted hostname",
        )


def _validate_percent_encoding(*components: str) -> None:
    """Reject malformed percent escapes before normalization."""
    if any(_INVALID_PERCENT_ESCAPE.search(component) for component in components):
        raise InvalidSourceUrlError(
            SourceRejectionReason.INVALID_URL,
            "source URL contains malformed percent encoding",
        )


def _normalize_url_component(component: str, safe: str) -> str:
    """Encode Unicode and normalize percent escapes without decoding reserved characters."""
    encoded = quote(component, safe=safe, encoding="utf-8", errors="strict")

    def normalize_escape(match: re.Match[str]) -> str:
        byte_value = int(match.group(1), 16)
        character = chr(byte_value)
        return character if character in _UNRESERVED_CHARACTERS else f"%{byte_value:02X}"

    return _PERCENT_ESCAPE.sub(normalize_escape, encoded)


def _normalize_query(query: str) -> str:
    """Remove known tracking fields while preserving functional field order and values."""
    if not query:
        return ""
    kept: list[str] = []
    for component in query.split("&"):
        raw_key = component.partition("=")[0]
        try:
            key = unquote_plus(raw_key, encoding="utf-8", errors="strict").casefold()
        except UnicodeDecodeError as error:
            raise InvalidSourceUrlError(
                SourceRejectionReason.INVALID_URL,
                "source URL query contains invalid UTF-8 encoding",
            ) from error
        if key not in _TRACKING_PARAMETERS:
            kept.append(_normalize_url_component(component, _QUERY_SAFE_CHARACTERS))
    return "&".join(kept)


def _matches_any_domain(hostname: str, domains: Iterable[str]) -> bool:
    """Match exact domains or subdomains without accepting lookalike suffixes."""
    for domain in domains:
        try:
            normalized_domain = _normalize_hostname(str(domain).lstrip("."))
        except InvalidSourceUrlError:
            continue
        if hostname == normalized_domain or hostname.endswith(f".{normalized_domain}"):
            return True
    return False


def _classify_source(url: HttpUrl) -> SourceTypeClassification:
    """Infer only technical types supported by a clear URL extension."""
    path = unquote(urlsplit(str(url)).path).casefold()
    extension = PurePosixPath(path).suffix
    source_type = _EXTENSION_TYPES.get(extension)
    if source_type is None:
        return SourceTypeClassification(
            source_type=DiscoverySourceType.UNKNOWN,
            status=SourceTypeStatus.UNKNOWN,
        )
    return SourceTypeClassification(
        source_type=source_type,
        status=SourceTypeStatus.INFERRED,
        evidence=f"URL path uses the {extension} extension.",
    )


def _result_precedence(result: SearchResult) -> tuple[int, str, str]:
    """Rank conflicting primary metadata independently from input ordering."""
    return (result.rank, result.provider.casefold(), result.result_id.hex)


def _provenance_order(result: SearchResult) -> tuple[str, str, int, str]:
    """Produce a stable provenance order across queries and providers."""
    return (
        result.query_id.hex,
        result.provider.casefold(),
        result.rank,
        result.result_id.hex,
    )


def _sanitize_url_for_report(value: str) -> str:
    """Remove embedded credentials from a rejected URL report."""
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        if hostname is None:
            return "<invalid-url>"
        port = parsed.port
        host = f"[{hostname}]" if ":" in hostname else hostname
        netloc = host if port is None else f"{host}:{port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except (UnicodeError, ValueError):
        return "<invalid-url>"
