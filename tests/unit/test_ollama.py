"""Tests for the Ollama HTTP adapter without network access."""

import json

import httpx
import pytest

from agentic_scraper.infrastructure.ollama import OllamaStructuredOutputModel
from agentic_scraper.interfaces.structured_output import (
    ModelProviderError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)


def make_model(handler: httpx.MockTransport) -> tuple[OllamaStructuredOutputModel, httpx.Client]:
    """Build an adapter and its injected mock HTTP client."""
    client = httpx.Client(transport=handler)
    model = OllamaStructuredOutputModel(
        base_url="http://localhost:11434/",
        model="test-model",
        timeout_seconds=5,
        api_key="secret-token",
        client=client,
    )
    return model, client


def complete(model: OllamaStructuredOutputModel) -> str:
    """Invoke an adapter with representative structured-output arguments."""
    return model.complete(
        system_prompt="System rules",
        user_prompt="User data",
        json_schema={"type": "object"},
    )


def test_ollama_sends_schema_and_returns_message_content() -> None:
    """The adapter should use native chat structured output without streaming."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url == "http://localhost:11434/api/chat"
        assert request.headers["Authorization"] == "Bearer secret-token"
        assert payload["format"] == {"type": "object"}
        assert payload["stream"] is False
        assert payload["options"] == {"temperature": 0}
        return httpx.Response(200, json={"message": {"content": '{"ok":true}'}})

    model, client = make_model(httpx.MockTransport(handler))
    with client:
        assert complete(model) == '{"ok":true}'


def test_ollama_manages_default_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production path should create and close its own HTTP client."""
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, json={"message": {"content": "{}"}})
        )
    )

    def client_factory(*, timeout: httpx.Timeout) -> httpx.Client:
        assert timeout
        return client

    monkeypatch.setattr(httpx, "Client", client_factory)
    model = OllamaStructuredOutputModel(
        base_url="http://localhost:11434",
        model="test-model",
        timeout_seconds=5,
    )

    assert complete(model) == "{}"
    assert client.is_closed


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(400, ModelProviderError), (503, ModelUnavailableError)],
)
def test_ollama_translates_http_errors(
    status_code: int,
    error_type: type[ModelProviderError],
) -> None:
    """HTTP errors should be exposed without leaking response bodies."""
    transport = httpx.MockTransport(lambda _request: httpx.Response(status_code, text="secret"))
    model, client = make_model(transport)

    with client, pytest.raises(error_type, match=str(status_code)):
        complete(model)


@pytest.mark.parametrize(
    ("transport_error", "error_type"),
    [
        (httpx.ReadTimeout("late"), ModelTimeoutError),
        (httpx.ConnectError("offline"), ModelUnavailableError),
    ],
)
def test_ollama_translates_transport_errors(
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
    [httpx.Response(200, text="not-json"), httpx.Response(200, json={"message": {}})],
)
def test_ollama_rejects_invalid_response_envelope(response: httpx.Response) -> None:
    """Malformed successful responses should not reach planning validation."""
    model, client = make_model(httpx.MockTransport(lambda _request: response))

    with client, pytest.raises(ModelResponseError, match="invalid chat response"):
        complete(model)
