"""Asynchronous Brave Web Search adapter."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import TracebackType
from typing import Self

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, TypeAdapter, ValidationError

from agentic_scraper.interfaces.search import (
    SearchAuthenticationError,
    SearchProviderError,
    SearchRateLimitError,
    SearchResponseError,
    SearchTimeoutError,
    SearchUnavailableError,
    UnsupportedSearchQueryError,
)
from agentic_scraper.models.discovery import SearchQuery, SearchResult

_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
_PROVIDER_NAME = "brave"
_MAX_RESULTS = 20
_MAX_QUERY_CHARACTERS = 600
_MAX_QUERY_WORDS = 75
_ISO_LANGUAGE_CODE_LENGTH = 2
_MAX_RESPONSE_BYTES = 2_000_000
_MAX_RETRIES = 5
_BASE_RETRY_DELAY_SECONDS = 0.5
_MAX_RETRY_DELAY_SECONDS = 10.0
_SERVER_ERROR_STATUS = 500
_LOGGER = logging.getLogger(__name__)
_AWARE_DATETIME_ADAPTER = TypeAdapter(AwareDatetime)

_AUTHENTICATION_ERROR_CODES = frozenset(
    {
        "API_KEY_EXPIRED",
        "API_KEY_NOT_GRANTED",
        "API_KEY_PLAN_INACTIVE",
        "OPTION_NOT_IN_PLAN",
        "SUBSCRIPTION_TOKEN_DEACTIVATED",
        "SUBSCRIPTION_TOKEN_INACTIVE",
        "SUBSCRIPTION_TOKEN_INVALID",
    }
)


class _BraveWebResult(BaseModel):
    """Relevant, validated subset of one Brave web result."""

    model_config = ConfigDict(extra="ignore")

    title: str
    url: str
    description: str | None = None
    page_age: str | None = None


class _BraveWebResults(BaseModel):
    """Relevant subset of Brave's web result container."""

    model_config = ConfigDict(extra="ignore")

    results: tuple[_BraveWebResult, ...]


class _BraveSearchResponse(BaseModel):
    """Relevant subset of a successful Brave search response."""

    model_config = ConfigDict(extra="ignore")

    web: _BraveWebResults | None = None


class _BraveErrorDetails(BaseModel):
    """Relevant subset of a Brave error object."""

    model_config = ConfigDict(extra="ignore")

    code: str


class _BraveErrorResponse(BaseModel):
    """Relevant subset of a Brave error response."""

    model_config = ConfigDict(extra="ignore")

    error: _BraveErrorDetails


@dataclass(frozen=True, slots=True)
class _BufferedResponse:
    """Bounded response data retained after the HTTP stream is closed."""

    status_code: int
    headers: httpx.Headers
    content: bytes


class BraveSearchProvider:
    """Search the web through Brave and return provider-neutral results."""

    def __init__(  # noqa: PLR0913 - Explicit dependencies keep HTTP and time testable.
        self,
        *,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Configure the adapter without making an HTTP request."""
        if not api_key.strip():
            msg = "Brave Search API key must not be blank"
            raise ValueError(msg)
        if timeout_seconds <= 0:
            msg = "Brave Search timeout must be positive"
            raise ValueError(msg)
        if not 0 <= max_retries <= _MAX_RETRIES:
            msg = f"Brave Search max_retries must be between 0 and {_MAX_RETRIES}"
            raise ValueError(msg)

        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_seconds)
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock or (lambda: datetime.now(UTC))
        self._client = client or httpx.AsyncClient(timeout=self._timeout, follow_redirects=False)
        self._owns_client = client is None
        self._request_semaphore = asyncio.Semaphore(1)

    async def __aenter__(self) -> Self:
        """Enter an explicit adapter lifecycle scope."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close an internally owned HTTP client when leaving the scope."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the internally owned client without closing injected clients."""
        if self._owns_client:
            await self._client.aclose()

    async def search(self, query: SearchQuery) -> tuple[SearchResult, ...]:
        """Execute one Brave web search with bounded transient retries."""
        params = self._build_params(query)
        started_at = time.monotonic()

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._send(params)
            except SearchResponseError:
                self._log_failure(started_at, attempt + 1, "SearchResponseError")
                raise
            except httpx.TimeoutException as transport_error:
                if attempt < self._max_retries:
                    await self._wait_before_retry(attempt, "timeout")
                    continue
                self._log_failure(started_at, attempt + 1, "timeout")
                msg = "Brave Search request timed out"
                raise SearchTimeoutError(msg) from transport_error
            except httpx.RequestError as transport_error:
                if attempt < self._max_retries:
                    await self._wait_before_retry(attempt, "connection")
                    continue
                self._log_failure(started_at, attempt + 1, "connection")
                msg = "Brave Search is unavailable"
                raise SearchUnavailableError(msg) from transport_error

            error_code = self._extract_error_code(response)
            if self._is_transient_response(response.status_code, error_code):
                if attempt < self._max_retries:
                    delay = self._retry_delay(attempt, response.headers, error_code)
                    await self._wait_before_retry(attempt, "provider", delay)
                    continue
                mapped_error = self._response_error(response.status_code, error_code)
                self._log_failure(started_at, attempt + 1, type(mapped_error).__name__)
                raise mapped_error

            if response.status_code != httpx.codes.OK:
                mapped_error = self._response_error(response.status_code, error_code)
                self._log_failure(started_at, attempt + 1, type(mapped_error).__name__)
                raise mapped_error

            results = self._normalize_with_logging(response, query, started_at, attempt + 1)
            _LOGGER.info(
                "Brave Search request completed duration_seconds=%.3f result_count=%d attempts=%d",
                time.monotonic() - started_at,
                len(results),
                attempt + 1,
            )
            return results

        msg = "Brave Search retry loop ended unexpectedly"  # pragma: no cover
        raise RuntimeError(msg)  # pragma: no cover

    def _normalize_with_logging(
        self,
        response: _BufferedResponse,
        query: SearchQuery,
        started_at: float,
        attempts: int,
    ) -> tuple[SearchResult, ...]:
        """Normalize a response while recording a sanitized validation failure."""
        try:
            return self._normalize_response(response, query)
        except SearchResponseError:
            self._log_failure(started_at, attempts, "SearchResponseError")
            raise

    async def _send(self, params: Mapping[str, str | int | bool]) -> _BufferedResponse:
        """Perform one bounded HTTPS request without following redirects."""
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "User-Agent": "agentic-scraper/0.1",
            "X-Subscription-Token": self._api_key,
        }
        async with (
            self._request_semaphore,
            self._client.stream(
                "GET",
                _ENDPOINT,
                params=params,
                headers=headers,
                timeout=self._timeout,
                follow_redirects=False,
            ) as response,
        ):
            content = await self._read_bounded(response)
            return _BufferedResponse(
                status_code=response.status_code,
                headers=httpx.Headers(response.headers),
                content=content,
            )

    @staticmethod
    async def _read_bounded(response: httpx.Response) -> bytes:
        """Read a response while enforcing a strict decompressed size limit."""
        declared_length = response.headers.get("Content-Length")
        if declared_length is not None:
            try:
                if int(declared_length) > _MAX_RESPONSE_BYTES:
                    msg = "Brave Search response exceeds the size limit"
                    raise SearchResponseError(msg)
            except ValueError:
                pass

        content = bytearray()
        async for chunk in response.aiter_bytes():
            content.extend(chunk)
            if len(content) > _MAX_RESPONSE_BYTES:
                msg = "Brave Search response exceeds the size limit"
                raise SearchResponseError(msg)
        return bytes(content)

    @staticmethod
    def _build_params(query: SearchQuery) -> dict[str, str | int | bool]:
        """Translate a provider-neutral query into supported Brave parameters."""
        if query.max_results > _MAX_RESULTS:
            msg = f"Brave Search supports at most {_MAX_RESULTS} results per query"
            raise UnsupportedSearchQueryError(msg)
        if query.geographic_scope:
            msg = "Brave Search cannot map free-text geographic_scope to a country safely"
            raise UnsupportedSearchQueryError(msg)
        if query.preferred_domains:
            msg = "Brave Search cannot guarantee preferred-domain ranking without plan features"
            raise UnsupportedSearchQueryError(msg)

        query_text = query.query
        for domain in query.excluded_domains:
            query_text = f"{query_text} NOT site:{domain}"
        if len(query_text) > _MAX_QUERY_CHARACTERS or len(query_text.split()) > _MAX_QUERY_WORDS:
            msg = "Brave Search query exceeds the provider length limit"
            raise UnsupportedSearchQueryError(msg)

        params: dict[str, str | int | bool] = {
            "q": query_text,
            "count": query.max_results,
            "country": "ALL",
            "result_filter": "web",
            "text_decorations": False,
        }
        if query.language is not None:
            primary_language = query.language.partition("-")[0].lower()
            if len(primary_language) != _ISO_LANGUAGE_CODE_LENGTH:
                msg = "Brave Search requires a two-letter search language"
                raise UnsupportedSearchQueryError(msg)
            params["search_lang"] = primary_language
        return params

    def _normalize_response(
        self,
        response: _BufferedResponse,
        query: SearchQuery,
    ) -> tuple[SearchResult, ...]:
        """Validate and normalize one successful Brave response atomically."""
        payload = self._decode_json(response, require_json_content_type=True)
        try:
            parsed = _BraveSearchResponse.model_validate(payload)
            web_results = parsed.web.results if parsed.web is not None else ()
            retrieved_at = self._clock()
            return tuple(
                SearchResult(
                    query_id=query.query_id,
                    title=result.title,
                    url=result.url,
                    description=result.description,
                    rank=rank,
                    provider=_PROVIDER_NAME,
                    published_at=self._parse_published_at(result.page_age),
                    retrieved_at=retrieved_at,
                )
                for rank, result in enumerate(web_results, start=1)
            )
        except (ValidationError, ValueError) as error:
            msg = "Brave Search returned an invalid web search response"
            raise SearchResponseError(msg) from error

    @staticmethod
    def _parse_published_at(value: str | None) -> AwareDatetime | None:
        """Keep only publication timestamps whose timezone is explicit."""
        if value is None:
            return None
        try:
            return _AWARE_DATETIME_ADAPTER.validate_python(value)
        except ValidationError:
            _LOGGER.warning("Brave Search omitted an unrepresentable publication timestamp")
            return None

    @classmethod
    def _extract_error_code(cls, response: _BufferedResponse) -> str | None:
        """Extract a documented Brave error code without trusting the response body."""
        try:
            payload = cls._decode_json(response, require_json_content_type=False)
            return _BraveErrorResponse.model_validate(payload).error.code
        except (SearchResponseError, ValidationError):
            return None

    @staticmethod
    def _decode_json(
        response: _BufferedResponse,
        *,
        require_json_content_type: bool,
    ) -> object:
        """Decode JSON after validating the response media type when required."""
        content_type = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
        if require_json_content_type and content_type != "application/json":
            msg = "Brave Search returned a non-JSON response"
            raise SearchResponseError(msg)
        try:
            return json.loads(response.content)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            msg = "Brave Search returned invalid JSON"
            raise SearchResponseError(msg) from error

    @staticmethod
    def _is_transient_response(status_code: int, error_code: str | None) -> bool:
        """Identify only documented or conventional transient provider failures."""
        return status_code >= _SERVER_ERROR_STATUS or (
            status_code == httpx.codes.TOO_MANY_REQUESTS and error_code == "RATE_LIMITED"
        )

    @staticmethod
    def _response_error(status_code: int, error_code: str | None) -> SearchProviderError:
        """Map Brave HTTP and application errors to the common search hierarchy."""
        if status_code in {httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN} or (
            error_code in _AUTHENTICATION_ERROR_CODES
        ):
            return SearchAuthenticationError("Brave Search authentication or access was rejected")
        if status_code in {httpx.codes.PAYMENT_REQUIRED, httpx.codes.TOO_MANY_REQUESTS}:
            return SearchRateLimitError("Brave Search usage limit was reached")
        if status_code in {httpx.codes.BAD_REQUEST, httpx.codes.UNPROCESSABLE_ENTITY}:
            return UnsupportedSearchQueryError("Brave Search rejected the query")
        if status_code >= _SERVER_ERROR_STATUS:
            return SearchUnavailableError("Brave Search is unavailable")
        return SearchProviderError(f"Brave Search request failed with HTTP {status_code}")

    @staticmethod
    def _retry_delay(
        attempt: int,
        headers: httpx.Headers,
        error_code: str | None,
    ) -> float:
        """Compute bounded exponential backoff, using Brave's reset header for rate limits."""
        base_delay = _BASE_RETRY_DELAY_SECONDS
        if error_code == "RATE_LIMITED":
            reset_value = headers.get("X-RateLimit-Reset", "1").partition(",")[0].strip()
            try:
                base_delay = max(float(reset_value), _BASE_RETRY_DELAY_SECONDS)
            except ValueError:
                base_delay = 1.0
        return min(base_delay * (2.0**attempt), _MAX_RETRY_DELAY_SECONDS)

    async def _wait_before_retry(
        self,
        attempt: int,
        reason: str,
        delay: float | None = None,
    ) -> None:
        """Log and wait before one bounded additional request."""
        resolved_delay = (
            min(_BASE_RETRY_DELAY_SECONDS * (2.0**attempt), _MAX_RETRY_DELAY_SECONDS)
            if delay is None
            else delay
        )
        _LOGGER.warning(
            "Brave Search request retry attempt=%d delay_seconds=%.3f reason=%s",
            attempt + 1,
            resolved_delay,
            reason,
        )
        await self._sleep(resolved_delay)

    @staticmethod
    def _log_failure(started_at: float, attempts: int, error_type: str) -> None:
        """Log a sanitized terminal failure summary."""
        _LOGGER.error(
            "Brave Search request failed duration_seconds=%.3f attempts=%d error_type=%s",
            time.monotonic() - started_at,
            attempts,
            error_type,
        )
