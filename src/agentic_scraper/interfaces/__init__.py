"""Ports implemented by external service adapters."""

from agentic_scraper.interfaces.search import (
    SearchAuthenticationError,
    SearchProvider,
    SearchProviderError,
    SearchRateLimitError,
    SearchResponseError,
    SearchTimeoutError,
    SearchUnavailableError,
    UnsupportedSearchQueryError,
)
from agentic_scraper.interfaces.structured_output import (
    ModelProviderError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
    StructuredOutputModel,
)

__all__ = [
    "ModelProviderError",
    "ModelResponseError",
    "ModelTimeoutError",
    "ModelUnavailableError",
    "SearchAuthenticationError",
    "SearchProvider",
    "SearchProviderError",
    "SearchRateLimitError",
    "SearchResponseError",
    "SearchTimeoutError",
    "SearchUnavailableError",
    "StructuredOutputModel",
    "UnsupportedSearchQueryError",
]
