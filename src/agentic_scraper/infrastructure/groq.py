"""Groq structured-output adapter using the OpenAI-compatible chat API."""

from collections.abc import Mapping

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from agentic_scraper.interfaces.structured_output import (
    ModelProviderError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)

_CHAT_COMPLETIONS_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
_SERVER_ERROR_STATUS = 500


class _ChatMessage(BaseModel):
    """Relevant subset of a Groq chat message."""

    model_config = ConfigDict(extra="ignore")

    content: str


class _ChatChoice(BaseModel):
    """Relevant subset of a Groq chat completion choice."""

    model_config = ConfigDict(extra="ignore")

    message: _ChatMessage


class _ChatCompletion(BaseModel):
    """Relevant subset of a Groq chat completion response."""

    model_config = ConfigDict(extra="ignore")

    choices: tuple[_ChatChoice, ...]


class GroqStructuredOutputModel:
    """Generate schema-constrained JSON through GroqCloud."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the adapter without performing network I/O."""
        if not api_key:
            msg = "Groq requires a non-empty API key"
            raise ValueError(msg)
        self._api_key = api_key
        self._model = model
        self._timeout = httpx.Timeout(timeout_seconds)
        self._max_output_tokens = max_output_tokens
        self._client = client

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Mapping[str, object],
    ) -> str:
        """Request one non-streaming structured completion from Groq."""
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_completion_tokens": self._max_output_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "agentic_scraper_response",
                    "strict": False,
                    "schema": dict(json_schema),
                },
            },
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "agentic-scraper/0.1",
        }

        if self._client is not None:
            response = self._send(self._client, payload, headers)
        else:
            with httpx.Client(timeout=self._timeout, follow_redirects=False) as client:
                response = self._send(client, payload, headers)

        try:
            parsed_response = _ChatCompletion.model_validate(response.json())
            choice = parsed_response.choices[0]
        except (IndexError, ValueError, ValidationError) as error:
            msg = "Groq returned an invalid chat completion"
            raise ModelResponseError(msg) from error
        return choice.message.content

    def _send(
        self,
        client: httpx.Client,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> httpx.Response:
        """Send a request and translate transport errors into domain-facing failures."""
        try:
            response = client.post(
                _CHAT_COMPLETIONS_ENDPOINT,
                json=payload,
                headers=headers,
                timeout=self._timeout,
                follow_redirects=False,
            )
        except httpx.TimeoutException as error:
            msg = "Groq generation timed out"
            raise ModelTimeoutError(msg) from error
        except httpx.RequestError as error:
            msg = "Groq is unavailable"
            raise ModelUnavailableError(msg) from error

        if response.status_code >= _SERVER_ERROR_STATUS:
            msg = f"Groq is unavailable (HTTP {response.status_code})"
            raise ModelUnavailableError(msg)
        if response.is_error:
            msg = f"Groq rejected the request (HTTP {response.status_code})"
            raise ModelProviderError(msg)
        return response
