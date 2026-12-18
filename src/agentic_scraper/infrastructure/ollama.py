"""Ollama structured-output adapter using the native chat HTTP API."""

from collections.abc import Mapping

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from agentic_scraper.interfaces.structured_output import (
    ModelProviderError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)

_SERVER_ERROR_STATUS = 500


class _ChatMessage(BaseModel):
    """Relevant subset of an Ollama chat message."""

    model_config = ConfigDict(extra="ignore")

    content: str


class _ChatResponse(BaseModel):
    """Relevant subset of an Ollama chat response."""

    model_config = ConfigDict(extra="ignore")

    message: _ChatMessage


class OllamaStructuredOutputModel:
    """Generate schema-constrained JSON through an Ollama server."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float,
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the adapter without performing network I/O."""
        self._endpoint = f"{base_url.rstrip('/')}/api/chat"
        self._model = model
        self._timeout = httpx.Timeout(timeout_seconds)
        self._api_key = api_key
        self._client = client

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Mapping[str, object],
    ) -> str:
        """Request one non-streaming structured completion from Ollama."""
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": dict(json_schema),
            "options": {"temperature": 0},
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"

        if self._client is not None:
            response = self._send(self._client, payload, headers)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = self._send(client, payload, headers)

        try:
            parsed_response = _ChatResponse.model_validate(response.json())
        except (ValueError, ValidationError) as error:
            msg = "Ollama returned an invalid chat response"
            raise ModelResponseError(msg) from error
        return parsed_response.message.content

    def _send(
        self,
        client: httpx.Client,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> httpx.Response:
        """Send a request and translate transport errors into domain-facing failures."""
        try:
            response = client.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as error:
            msg = "Ollama generation timed out"
            raise ModelTimeoutError(msg) from error
        except httpx.RequestError as error:
            msg = "Ollama is unavailable"
            raise ModelUnavailableError(msg) from error

        if response.status_code >= _SERVER_ERROR_STATUS:
            msg = f"Ollama is unavailable (HTTP {response.status_code})"
            raise ModelUnavailableError(msg)
        if response.is_error:
            msg = f"Ollama rejected the request (HTTP {response.status_code})"
            raise ModelProviderError(msg)
        return response
