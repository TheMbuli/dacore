"""Concrete adapters for external systems."""

from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
from agentic_scraper.infrastructure.groq import GroqStructuredOutputModel
from agentic_scraper.infrastructure.ollama import OllamaStructuredOutputModel

__all__ = ["BraveSearchProvider", "GroqStructuredOutputModel", "OllamaStructuredOutputModel"]
