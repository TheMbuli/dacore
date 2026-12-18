"""Standard-library logging configuration."""

import logging.config

from agentic_scraper.core.config import Settings, get_settings


def configure_logging(settings: Settings | None = None) -> None:
    """Configure concise application logging without serializing configuration values."""
    resolved_settings = settings or get_settings()
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s %(levelname)s %(name)s: %(message)s",
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "level": resolved_settings.log_level,
                },
            },
            "root": {
                "handlers": ["console"],
                "level": resolved_settings.log_level,
            },
        }
    )
