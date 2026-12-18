"""Tests for typed application settings."""

import pytest
from pydantic import ValidationError

from agentic_scraper.core.config import Settings


def test_settings_use_safe_defaults() -> None:
    """Default settings should be suitable for local development."""
    settings = Settings(_env_file=None)

    assert settings.environment == "development"
    assert settings.log_level == "INFO"


def test_settings_reject_invalid_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid environment configuration should fail during loading."""
    monkeypatch.setenv("AGENTIC_SCRAPER_LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
