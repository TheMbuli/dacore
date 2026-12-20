"""Tests for the Groq HTTP adapter without network access."""

import json

import httpx
import pytest
from pydantic import SecretStr

from agentic_scraper.__main__ import create_structured_output_model
from agentic_scraper.core.config import Settings
from agentic_scraper.infrastructure.groq import GroqStructuredOutputModel
from agentic_scraper.interfaces.structured_output import (
    ModelProviderError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)

MAX_OUTPUT_TOKENS = 2_048


def make_model(handler: httpx.MockTransport) -> tuple[GroqStructuredOutputModel, httpx.Client]:
    """Build an adapter and its injected mock HTTP client."""
    client = httpx.Client(transport=handler)
    model = GroqStructuredOutputModel(
        api_key="secret-token",
        model="openai/gpt-oss-20b",
        timeout_seconds=5,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        client=client,
    )
    return model, client


def complete(model: GroqStructuredOutputModel) -> str:
    """Invoke an adapter with representative structured-output arguments."""
    return model.complete(
        system_prompt="System rules",
        user_prompt="User data",
        json_schema={"type": "object"},
    )


def test_groq_sends_schema_to_fixed_endpoint_and_returns_content() -> None:
    """The adapter should constrain output and keep credentials on Groq's fixed host."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer secret-token"
        assert request.headers["User-Agent"] == "agentic-scraper/0.1"
        assert payload["model"] == "openai/gpt-oss-20b"
        assert payload["messages"] == [
            {"role": "system", "content": "System rules"},
            {"role": "user", "content": "User data"},
        ]
        assert payload["max_completion_tokens"] == MAX_OUTPUT_TOKENS
        assert payload["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "agentic_scraper_response",
                "strict": False,
                "schema": {"type": "object"},
            },
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    model, client = make_model(httpx.MockTransport(handler))
    with client:
        assert complete(model) == '{"ok":true}'


def test_groq_manages_default_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production path should create a non-redirecting client and close it."""
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "{}"}}]},
            )
        )
    )

    def client_factory(*, timeout: httpx.Timeout, follow_redirects: bool) -> httpx.Client:
        assert timeout
        assert follow_redirects is False
        return client

    monkeypatch.setattr(httpx, "Client", client_factory)
    model = GroqStructuredOutputModel(
        api_key="secret-token",
        model="openai/gpt-oss-20b",
        timeout_seconds=5,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    assert complete(model) == "{}"
    assert client.is_closed


def test_groq_requires_an_api_key() -> None:
    """An empty credential should be rejected before any request is attempted."""
    with pytest.raises(ValueError, match="non-empty API key"):
        GroqStructuredOutputModel(
            api_key="",
            model="openai/gpt-oss-20b",
            timeout_seconds=5,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )


def test_composition_selects_groq() -> None:
    """The composition root should honor the configured model provider."""
    settings = Settings(
        llm_provider="groq",
        llm_model="openai/gpt-oss-20b",
        llm_api_key=SecretStr("secret-token"),
        _env_file=None,
    )

    assert isinstance(create_structured_output_model(settings), GroqStructuredOutputModel)


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(400, ModelProviderError), (429, ModelProviderError), (503, ModelUnavailableError)],
)
def test_groq_translates_http_errors(
    status_code: int,
    error_type: type[ModelProviderError],
) -> None:
    """HTTP errors should be exposed without leaking response bodies."""
    transport = httpx.MockTransport(lambda _request: httpx.Response(status_code, text="secret"))
    model, client = make_model(transport)

    with client, pytest.raises(error_type, match=str(status_code)) as caught:
        complete(model)
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    ("transport_error", "error_type"),
    [
        (httpx.ReadTimeout("late"), ModelTimeoutError),
        (httpx.ConnectError("offline"), ModelUnavailableError),
    ],
)
def test_groq_translates_transport_errors(
    transport_error: httpx.RequestError,
    error_type: type[ModelProviderError],
) -> None:
    """Timeout and connectivity failures should remain distinguishable."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise transport_error

    model, client = make_model(httpx.MockTransport(handler))
    with client, pytest.raises(error_type):
        complete(model)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not-json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
    ],
)
def test_groq_rejects_invalid_response_envelope(response: httpx.Response) -> None:
    """Malformed successful responses should not reach planning validation."""
    model, client = make_model(httpx.MockTransport(lambda _request: response))

    with client, pytest.raises(ModelResponseError, match="invalid chat completion"):
        complete(model)
