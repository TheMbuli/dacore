"""Agentic Scraper package."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agentic-scraper")
except PackageNotFoundError:  # pragma: no cover - only possible outside an installed project
    __version__ = "0.0.0"

__all__ = ["__version__"]
