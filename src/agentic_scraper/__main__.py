"""Command-line interface for Agentic Scraper."""

import argparse
import sys
from collections.abc import Callable, Sequence

from pydantic import ValidationError

from agentic_scraper.agents.planning import InvalidPlanningResponseError, PlanningAgent
from agentic_scraper.core.config import Settings, get_settings
from agentic_scraper.core.logging import configure_logging
from agentic_scraper.infrastructure.ollama import OllamaStructuredOutputModel
from agentic_scraper.interfaces.structured_output import ModelProviderError
from agentic_scraper.models.planning import (
    ClarificationAnswer,
    ClarificationRequired,
    ClarificationResponse,
    PlanningTerminated,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.sessions import PlanningSessionSnapshot, PlanningSessionStatus
from agentic_scraper.workflows.sessions import PlanningSessionError, PlanningSessionManager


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
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for clarification answers and resume until planning finishes.",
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


def run_interactive_session(
    manager: PlanningSessionManager,
    snapshot: PlanningSessionSnapshot,
    *,
    input_func: Callable[[str], str],
) -> PlanningSessionSnapshot:
    """Render clarification questions and resume until the session terminates."""
    current = snapshot
    while current.status is PlanningSessionStatus.SUSPENDED:
        result = current.result
        if not isinstance(result, ClarificationRequired):
            msg = "suspended planning session has no clarification request"
            raise PlanningSessionError(msg)
        clarification = result.clarification
        print("\nClarification required:\n")
        answers: list[ClarificationAnswer] = []
        for index, question in enumerate(clarification.questions, start=1):
            while True:
                try:
                    value = input_func(f"{index}. {question}\n> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nCancelling planning...", file=sys.stderr)
                    return manager.cancel(current.session_id)
                if value.strip().casefold() in {"/cancel", "cancel"}:
                    return manager.cancel(current.session_id)
                if value.strip():
                    answers.append(ClarificationAnswer(question=question, answer=value))
                    break
                print("A non-empty answer is required, or enter /cancel.", file=sys.stderr)

        response = ClarificationResponse(
            action="answer",
            request_id=clarification.request_id,
            clarification_id=clarification.clarification_id,
            answers=tuple(answers),
        )
        print("\nResuming planning...")
        current = manager.resume(current.session_id, response)
    return current


def main(
    argv: Sequence[str] | None = None,
    *,
    agent: PlanningAgent | None = None,
    input_func: Callable[[str], str] = input,
) -> int:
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
    manager = PlanningSessionManager(
        planning_agent,
        max_clarification_cycles=settings.planning_max_clarification_cycles,
    )
    try:
        snapshot = manager.start(request)
        if arguments.interactive:
            snapshot = run_interactive_session(manager, snapshot, input_func=input_func)
    except (InvalidPlanningResponseError, ModelProviderError, PlanningSessionError) as error:
        print(f"Planning failed: {error}", file=sys.stderr)
        return 1
    result = snapshot.result
    print(result.model_dump_json(indent=2))
    if isinstance(result, PlanningTerminated) and result.reason == "clarification_limit_reached":
        return 1
    return 0


def entrypoint() -> None:
    """Run the installed console script."""
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
