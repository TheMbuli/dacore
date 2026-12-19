"""Typed application configuration."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables and an optional local file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="AGENTIC_SCRAPER_",
        extra="ignore",
        frozen=True,
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "qwen3:8b"
    llm_base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: Annotated[float, Field(gt=0)] = 60.0
    llm_max_validation_attempts: Annotated[int, Field(ge=1, le=5)] = 2
    planning_max_clarification_cycles: Annotated[int, Field(ge=1, le=10)] = 3
    brave_search_api_key: SecretStr | None = None
    brave_search_timeout_seconds: Annotated[float, Field(gt=0)] = 10.0
    brave_search_max_retries: Annotated[int, Field(ge=0, le=5)] = 2


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the immutable process configuration."""
    return Settings()
