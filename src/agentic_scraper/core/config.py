"""Typed application configuration."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_scraper.models.access import AccessPolicy, BrowserPolicy
from agentic_scraper.models.common import ContractModel
from agentic_scraper.models.content import ProcessingLimits
from agentic_scraper.models.storage import StoragePolicy


class ScrapingEngineSettings(ContractModel):
    """Conservative orchestration limits independent from network policy."""

    max_concurrency: Annotated[int, Field(ge=1, le=100)] = 4
    max_domain_concurrency: Annotated[int, Field(ge=1, le=100)] = 1
    allow_browser_fallback: bool = False


class Settings(BaseSettings):
    """Configuration loaded from environment variables and an optional local file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="AGENTIC_SCRAPER_",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )

    browser: BrowserPolicy = Field(default_factory=BrowserPolicy)
    scraping: ScrapingEngineSettings = Field(default_factory=ScrapingEngineSettings)
    storage: StoragePolicy = Field(default_factory=StoragePolicy)
    session_database_path: str = "data/sessions.sqlite3"
    session_page_size: Annotated[int, Field(ge=1, le=500)] = 50
    processing: ProcessingLimits = Field(default_factory=ProcessingLimits)
    access: AccessPolicy = Field(default_factory=AccessPolicy)
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    llm_provider: Literal["groq", "ollama"] = "ollama"
    llm_model: str = "qwen3:8b"
    llm_base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: Annotated[float, Field(gt=0)] = 60.0
    llm_max_output_tokens: Annotated[int, Field(ge=1, le=32_768)] = 8_192
    llm_max_validation_attempts: Annotated[int, Field(ge=1, le=5)] = 2
    planning_max_clarification_cycles: Annotated[int, Field(ge=1, le=10)] = 3
    brave_search_api_key: SecretStr | None = None
    brave_search_timeout_seconds: Annotated[float, Field(gt=0)] = 10.0
    brave_search_max_retries: Annotated[int, Field(ge=0, le=5)] = 2
    discovery_max_iterations: Annotated[int, Field(ge=1, le=100)] = 5
    discovery_max_queries: Annotated[int, Field(ge=1, le=1_000)] = 10
    discovery_max_provider_calls: Annotated[int, Field(ge=1, le=1_000)] = 10
    discovery_max_candidates: Annotated[int, Field(ge=1, le=10_000)] = 100
    discovery_max_evaluations: Annotated[int, Field(ge=0, le=10_000)] = 100
    discovery_max_reformulations: Annotated[int, Field(ge=0, le=100)] = 2
    discovery_max_duration_seconds: Annotated[float, Field(gt=0, le=86_400)] = 300.0
    discovery_max_stagnant_iterations: Annotated[int, Field(ge=1, le=100)] = 2
    discovery_results_per_query: Annotated[int, Field(ge=1, le=20)] = 10
    discovery_target_sources: Annotated[int, Field(ge=1, le=10_000)] = 10

    @model_validator(mode="after")
    def validate_llm_credentials(self) -> "Settings":
        """Require provider credentials before composing an external model."""
        if self.llm_provider == "groq" and self.llm_api_key is None:
            msg = "AGENTIC_SCRAPER_LLM_API_KEY is required when LLM_PROVIDER is groq"
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the immutable process configuration."""
    return Settings()
