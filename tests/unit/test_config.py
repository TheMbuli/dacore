"""Tests for typed application settings."""

import pytest
from pydantic import ValidationError

from agentic_scraper.core.config import Settings


def test_settings_use_safe_defaults() -> None:
    """Default settings should be suitable for local development."""
    settings = Settings(_env_file=None)

    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "ollama"
    assert settings.llm_timeout_seconds > 0
    assert settings.planning_max_clarification_cycles > 0
    assert settings.brave_search_api_key is None
    assert settings.brave_search_timeout_seconds > 0
    assert settings.brave_search_max_retries >= 0


def test_settings_reject_invalid_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid environment configuration should fail during loading."""
    monkeypatch.setenv("AGENTIC_SCRAPER_LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_validate_attempt_limit_and_hide_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Planning limits should be bounded and secrets should remain masked."""
    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_MAX_VALIDATION_ATTEMPTS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_MAX_VALIDATION_ATTEMPTS", "2")
    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_API_KEY", "top-secret")
    settings = Settings(_env_file=None)
    assert "top-secret" not in repr(settings)


def test_settings_require_credentials_for_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq selection should require a secret while accepting a supported model."""
    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_PROVIDER", "groq")
    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_MODEL", "openai/gpt-oss-20b")
    with pytest.raises(ValidationError, match="LLM_API_KEY"):
        Settings(_env_file=None)

    monkeypatch.setenv("AGENTIC_SCRAPER_LLM_API_KEY", "groq-secret")
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "groq"
    assert settings.llm_model == "openai/gpt-oss-20b"
    assert "groq-secret" not in repr(settings)


def test_settings_bound_clarification_cycles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Human-in-the-loop cycles should have a small positive configured bound."""
    monkeypatch.setenv("AGENTIC_SCRAPER_PLANNING_MAX_CLARIFICATION_CYCLES", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("AGENTIC_SCRAPER_PLANNING_MAX_CLARIFICATION_CYCLES", "11")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_validate_and_hide_brave_search_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Brave Search limits should be bounded and its API key must remain masked."""
    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY", "brave-secret")
    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES", "3")
    settings = Settings(_env_file=None)

    assert settings.brave_search_api_key is not None
    assert settings.brave_search_api_key.get_secret_value() == "brave-secret"
    assert "brave-secret" not in repr(settings)

    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES", "6")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_MAX_RETRIES", "0")
    monkeypatch.setenv("AGENTIC_SCRAPER_BRAVE_SEARCH_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
