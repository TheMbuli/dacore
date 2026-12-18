"""Command-line interface for Agentic Scraper."""

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from agentic_scraper.agents.planning import InvalidPlanningResponseError, PlanningAgent
from agentic_scraper.core.config import Settings, get_settings
from agentic_scraper.core.logging import configure_logging
from agentic_scraper.infrastructure.ollama import OllamaStructuredOutputModel
from agentic_scraper.interfaces.structured_output import ModelProviderError
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.workflows.planning import run_planning_workflow


def build_parser() -> argparse.ArgumentParser:
    """Build the application argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentic-scraper",
        description="Generate a collection plan from a natural-language dataset request.",
    )
    parser.add_argument("prompt", help="Natural-language description of the required dataset.")
    parser.add_argument("--language", help="BCP 47 language code used by the request.")
    parser.add_argument(
        "--constraint",
        action="append",
        default=[],
        help="User constraint; may be supplied more than once.",
    )
    return parser


def create_planning_agent(settings: Settings) -> PlanningAgent:
    """Compose the configured provider adapter and planning agent."""
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    model = OllamaStructuredOutputModel(
        base_url=str(settings.llm_base_url),
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        api_key=api_key,
    )
    return PlanningAgent(model, max_validation_attempts=settings.llm_max_validation_attempts)


def main(argv: Sequence[str] | None = None, *, agent: PlanningAgent | None = None) -> int:
    """Run the command-line workflow and return a process exit code."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings)

    try:
        request = DatasetRequest(
            prompt=arguments.prompt,
            language=arguments.language,
            user_constraints=tuple(arguments.constraint),
        )
    except ValidationError as error:
        parser.error(error.errors()[0]["msg"])

    planning_agent = agent or create_planning_agent(settings)
    try:
        result = run_planning_workflow(request, planning_agent)
    except (InvalidPlanningResponseError, ModelProviderError) as error:
        print(f"Planning failed: {error}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    return 0


def entrypoint() -> None:
    """Run the installed console script."""
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
