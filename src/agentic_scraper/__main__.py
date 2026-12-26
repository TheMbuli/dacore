"""Command-line interface for Agentic Scraper."""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from pydantic import ValidationError

from agentic_scraper.agents.discovery import QueryReformulator
from agentic_scraper.agents.planning import InvalidPlanningResponseError, PlanningAgent
from agentic_scraper.core.config import Settings, get_settings
from agentic_scraper.core.logging import configure_logging
from agentic_scraper.infrastructure.brave_search import BraveSearchProvider
from agentic_scraper.infrastructure.groq import GroqStructuredOutputModel
from agentic_scraper.infrastructure.ollama import OllamaStructuredOutputModel
from agentic_scraper.infrastructure.scraping_composition import (
    ScrapingCompositionError,
    create_scraping_runner,
)
from agentic_scraper.infrastructure.sqlite_sessions import SQLiteSessionRepository
from agentic_scraper.interfaces.search import SearchProvider, SearchProviderError
from agentic_scraper.interfaces.session_repository import SessionNotFoundError
from agentic_scraper.interfaces.structured_output import ModelProviderError, StructuredOutputModel
from agentic_scraper.models.collection_sessions import CollectionSessionFilter, CollectionStatus
from agentic_scraper.models.discovery import DiscoveryBudget, DiscoveryResult
from agentic_scraper.models.planning import (
    ClarificationAnswer,
    ClarificationRequired,
    ClarificationResponse,
    PlanningTerminated,
    PlanReady,
)
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.models.scraping import ScrapingResult
from agentic_scraper.models.sessions import PlanningSessionSnapshot, PlanningSessionStatus
from agentic_scraper.services.collection_sessions import CollectionSessionService
from agentic_scraper.services.source_evaluation import SourceEvaluator
from agentic_scraper.services.source_processing import SourceProcessor
from agentic_scraper.workflows.collection import (
    CollectionWorkflowState,
    ScrapingRunner,
    build_collection_graph,
    build_scraping_request,
    initial_collection_state,
)
from agentic_scraper.workflows.discovery import build_discovery_graph, run_discovery_workflow
from agentic_scraper.workflows.sessions import PlanningSessionError, PlanningSessionManager

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--discover",
        action="store_true",
        help="Run bounded source discovery after a validated collection plan.",
    )
    mode.add_argument(
        "--collect",
        action="store_true",
        help="Run source discovery and the composed scraping engine after planning.",
    )
    mode.add_argument(
        "--plan-only",
        action="store_true",
        help="Generate only the collection plan (the default).",
    )
    return parser


def _session_command_parser() -> argparse.ArgumentParser:
    """Build the persistence-only session inspection parser."""
    parser = argparse.ArgumentParser(prog="agentic-scraper sessions")
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="List persisted collection sessions.")
    list_parser.add_argument("--status", choices=[status.value for status in CollectionStatus])
    list_parser.add_argument("--limit", type=int, default=50)
    list_parser.add_argument("--offset", type=int, default=0)
    for name in ("show", "status"):
        command = commands.add_parser(name, help=f"Show a persisted session {name}.")
        command.add_argument("session_id")
    return parser


def _session_database_path() -> Path:
    """Resolve the session database without composing any network dependency."""
    return Path(os.environ.get("AGENTIC_SCRAPER_SESSION_DATABASE_PATH", "data/sessions.sqlite3"))


def _run_session_command(argv: Sequence[str]) -> int:  # pragma: no cover - CLI boundary
    """Execute read-only session inspection commands."""
    arguments = _session_command_parser().parse_args(list(argv)[1:])
    service = CollectionSessionService(SQLiteSessionRepository(_session_database_path()))
    try:
        if arguments.command == "list":
            status = CollectionStatus(arguments.status) if arguments.status else None
            sessions = asyncio.run(
                service.list(
                    CollectionSessionFilter(
                        status=status,
                        limit=arguments.limit,
                        offset=arguments.offset,
                    )
                )
            )
            print(json.dumps([session.model_dump(mode="json") for session in sessions], indent=2))
            return 0
        session_id = UUID(arguments.session_id)
        session = asyncio.run(service.get(session_id))
    except (ValueError, SessionNotFoundError) as error:
        print(f"Session error: {error}", file=sys.stderr)
        return 1
    if arguments.command == "status":
        print(
            json.dumps({"session_id": str(session.session_id), "status": session.status}, indent=2)
        )
    else:
        print(session.model_dump_json(indent=2))
    return 0


def create_structured_output_model(settings: Settings) -> StructuredOutputModel:
    """Compose the configured structured-output provider adapter."""
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    if settings.llm_provider == "groq":
        if api_key is None:  # pragma: no cover - enforced by Settings validation
            msg = "Groq API key is required"
            raise ValueError(msg)
        return GroqStructuredOutputModel(
            api_key=api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    return OllamaStructuredOutputModel(
        base_url=str(settings.llm_base_url),
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        api_key=api_key,
    )


def create_planning_agent(settings: Settings) -> PlanningAgent:
    """Compose the configured provider adapter and planning agent."""
    model = create_structured_output_model(settings)
    return PlanningAgent(model, max_validation_attempts=settings.llm_max_validation_attempts)


def create_discovery_budget(settings: Settings) -> DiscoveryBudget:
    """Translate immutable settings to the provider-independent budget contract."""
    return DiscoveryBudget(
        max_iterations=settings.discovery_max_iterations,
        max_queries=settings.discovery_max_queries,
        max_provider_calls=settings.discovery_max_provider_calls,
        max_candidates=settings.discovery_max_candidates,
        max_evaluations=settings.discovery_max_evaluations,
        max_reformulations=settings.discovery_max_reformulations,
        max_duration_seconds=settings.discovery_max_duration_seconds,
        max_stagnant_iterations=settings.discovery_max_stagnant_iterations,
        results_per_query=settings.discovery_results_per_query,
        target_sources=settings.discovery_target_sources,
    )


async def _run_cli_discovery(  # pragma: no cover
    plan: PlanReady,
    settings: Settings,
    *,
    search_provider: SearchProvider | None,
    source_evaluator: SourceEvaluator | None,
    reformulator: QueryReformulator | None,
) -> DiscoveryResult:
    """Compose concrete adapters at the CLI boundary and run discovery."""
    model = None
    if source_evaluator is None or reformulator is None:
        model = create_structured_output_model(settings)
    if (source_evaluator is None or reformulator is None) and model is None:
        msg = "discovery model composition failed"
        raise RuntimeError(msg)
    if source_evaluator is None:
        if model is None:  # pragma: no cover - guarded by composition condition above
            msg = "discovery evaluation model composition failed"
            raise RuntimeError(msg)
        evaluator = SourceEvaluator(model)
    else:
        evaluator = source_evaluator
    if reformulator is None:
        if model is None:  # pragma: no cover - guarded by composition condition above
            msg = "query reformulation model composition failed"
            raise RuntimeError(msg)
        query_reformulator = QueryReformulator(
            model,
            max_validation_attempts=settings.llm_max_validation_attempts,
        )
    else:
        query_reformulator = reformulator
    budget = create_discovery_budget(settings)
    if search_provider is not None:
        return await run_discovery_workflow(
            plan.plan,
            budget,
            search_provider,
            SourceProcessor(),
            evaluator,
            reformulator=query_reformulator,
        )

    if settings.brave_search_api_key is None:
        msg = "AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY is required for --discover"
        raise SearchProviderError(msg)
    async with BraveSearchProvider(
        api_key=settings.brave_search_api_key.get_secret_value(),
        timeout_seconds=settings.brave_search_timeout_seconds,
        max_retries=settings.brave_search_max_retries,
    ) as provider:
        return await run_discovery_workflow(
            plan.plan,
            budget,
            provider,
            SourceProcessor(),
            evaluator,
            reformulator=query_reformulator,
        )


async def _run_cli_collection(  # pragma: no cover  # noqa: PLR0913 - explicit composition boundaries are injectable
    plan: PlanReady,
    settings: Settings,
    *,
    scraping_engine: ScrapingRunner | None,
    search_provider: SearchProvider | None,
    source_evaluator: SourceEvaluator | None,
    reformulator: QueryReformulator | None,
) -> ScrapingResult:
    """Run discovery and scraping with automatic or explicit engine composition."""
    discovery = await _run_cli_discovery(
        plan,
        settings,
        search_provider=search_provider,
        source_evaluator=source_evaluator,
        reformulator=reformulator,
    )
    if not discovery.sources:
        msg = "discovery returned no usable sources"
        raise ValueError(msg)
    if scraping_engine is not None:
        return await scraping_engine.run(build_scraping_request(plan, discovery))
    async with create_scraping_runner(settings) as production_runner:
        return await production_runner.run(build_scraping_request(plan, discovery))


async def _run_cli_collection_graph(  # pragma: no cover  # noqa: C901, PLR0913
    request: DatasetRequest,
    settings: Settings,
    *,
    planning_agent: PlanningAgent,
    scraping_engine: ScrapingRunner | None,
    search_provider: SearchProvider | None,
    source_evaluator: SourceEvaluator | None,
    reformulator: QueryReformulator | None,
    workflow_thread_id: UUID | None = None,
) -> CollectionWorkflowState:
    """Run the complete collection graph with production or injected dependencies."""
    model = None
    if source_evaluator is None or reformulator is None:
        model = create_structured_output_model(settings)
    if source_evaluator is None:
        if model is None:
            msg = "discovery evaluation model composition failed"
            raise RuntimeError(msg)
        evaluator = SourceEvaluator(model)
    else:
        evaluator = source_evaluator
    if reformulator is None:
        if model is None:
            msg = "query reformulation model composition failed"
            raise RuntimeError(msg)
        query_reformulator = QueryReformulator(
            model,
            max_validation_attempts=settings.llm_max_validation_attempts,
        )
    else:
        query_reformulator = reformulator

    async def execute(provider: SearchProvider, runner: ScrapingRunner) -> CollectionWorkflowState:
        discovery_graph = build_discovery_graph(
            provider,
            SourceProcessor(),
            evaluator,
            reformulator=query_reformulator,
        )
        graph = build_collection_graph(
            planning_agent,
            discovery_graph,
            create_discovery_budget(settings),
            scraping_engine=runner,
        )
        config: RunnableConfig = {"configurable": {"thread_id": str(workflow_thread_id or uuid4())}}
        state = await graph.ainvoke(
            initial_collection_state(
                request,
                max_clarification_cycles=settings.planning_max_clarification_cycles,
            ),
            config,
        )
        if state.get("planning_result") is None:
            checkpoint = graph.get_state(config)
            state = checkpoint.values
            if state.get("planning_result") is None:
                for task in checkpoint.tasks:
                    for pending_interrupt in task.interrupts:
                        value = pending_interrupt.value
                        if not isinstance(value, Mapping):
                            continue
                        clarification = value.get("clarification")
                        if not isinstance(clarification, Mapping):
                            continue
                        state = {
                            **state,
                            "planning_result": ClarificationRequired(
                                status="clarification_required",
                                clarification=clarification,
                            ),
                        }
                        return cast("CollectionWorkflowState", state)
        return cast("CollectionWorkflowState", state)

    async def with_runner(provider: SearchProvider) -> CollectionWorkflowState:
        if scraping_engine is not None:
            return await execute(provider, scraping_engine)
        async with create_scraping_runner(settings) as runner:
            return await execute(provider, runner)

    if search_provider is not None:
        return await with_runner(search_provider)
    if settings.brave_search_api_key is None:
        msg = "AGENTIC_SCRAPER_BRAVE_SEARCH_API_KEY is required for --collect"
        raise SearchProviderError(msg)
    async with BraveSearchProvider(
        api_key=settings.brave_search_api_key.get_secret_value(),
        timeout_seconds=settings.brave_search_timeout_seconds,
        max_retries=settings.brave_search_max_retries,
    ) as provider:
        return await with_runner(provider)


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


def main(  # noqa: C901, PLR0911, PLR0912, PLR0913, PLR0915 - explicit injectable CLI boundaries keep tests offline
    argv: Sequence[str] | None = None,
    *,
    agent: PlanningAgent | None = None,
    search_provider: SearchProvider | None = None,
    source_evaluator: SourceEvaluator | None = None,
    reformulator: QueryReformulator | None = None,
    scraping_engine: ScrapingRunner | None = None,
    input_func: Callable[[str], str] = input,
    session_service: CollectionSessionService | None = None,
    persist_sessions: bool = False,
) -> int:
    """Run the command-line workflow and return a process exit code."""
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] == "sessions":
        return _run_session_command(raw_argv)
    parser = build_parser()
    arguments = parser.parse_args(raw_argv)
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
    collection_session = None
    if arguments.collect and (
        persist_sessions or session_service is not None
    ):  # pragma: no cover - production boundary
        service = session_service or CollectionSessionService(
            SQLiteSessionRepository(Path(settings.session_database_path))
        )
        collection_session = asyncio.run(service.create(request))
        asyncio.run(service.transition(collection_session.session_id, CollectionStatus.PLANNING))
    if arguments.collect:
        if arguments.interactive:
            try:
                manager = PlanningSessionManager(
                    planning_agent,
                    max_clarification_cycles=settings.planning_max_clarification_cycles,
                )
                with redirect_stdout(sys.stderr):
                    initial_snapshot = manager.start(
                        request,
                        session_id=collection_session.session_id if collection_session else None,
                    )
                    if (  # pragma: no cover - production boundary
                        collection_session
                        and initial_snapshot.status is PlanningSessionStatus.SUSPENDED
                    ):
                        asyncio.run(
                            service.transition(
                                collection_session.session_id,
                                CollectionStatus.AWAITING_CLARIFICATION,
                            )
                        )
                    snapshot = run_interactive_session(
                        manager, initial_snapshot, input_func=input_func
                    )
                if not isinstance(snapshot.result, PlanReady):
                    if collection_session:  # pragma: no cover - production boundary
                        asyncio.run(
                            service.transition(
                                collection_session.session_id, CollectionStatus.CANCELLED
                            )
                        )
                    print(snapshot.result.model_dump_json(indent=2))
                    return 1 if isinstance(snapshot.result, PlanningTerminated) else 0
                if collection_session:  # pragma: no cover - production boundary
                    asyncio.run(
                        service.transition(collection_session.session_id, CollectionStatus.PLANNING)
                    )
                    asyncio.run(
                        service.transition(
                            collection_session.session_id, CollectionStatus.DISCOVERING
                        )
                    )
                    asyncio.run(
                        service.transition(collection_session.session_id, CollectionStatus.SCRAPING)
                    )
                scraping_result = asyncio.run(
                    _run_cli_collection(
                        snapshot.result,
                        settings,
                        scraping_engine=scraping_engine,
                        search_provider=search_provider,
                        source_evaluator=source_evaluator,
                        reformulator=reformulator,
                    )
                )
                if collection_session:  # pragma: no cover - production boundary
                    asyncio.run(
                        service.record_result(collection_session.session_id, scraping_result)
                    )
            except (  # pragma: no cover - external failure boundary
                InvalidPlanningResponseError,
                SearchProviderError,
                ModelProviderError,
                ScrapingCompositionError,
                PlanningSessionError,
                ValueError,
                RuntimeError,
            ) as error:
                if collection_session:
                    asyncio.run(
                        service.transition(collection_session.session_id, CollectionStatus.FAILED)
                    )
                print(f"Collection failed: {error}", file=sys.stderr)
                return 1
            print(scraping_result.model_dump_json(indent=2))
            return 1 if scraping_result.status.value in {"failed", "cancelled"} else 0
        try:
            final_state = asyncio.run(
                _run_cli_collection_graph(
                    request,
                    settings,
                    planning_agent=planning_agent,
                    scraping_engine=scraping_engine,
                    search_provider=search_provider,
                    source_evaluator=source_evaluator,
                    reformulator=reformulator,
                    workflow_thread_id=collection_session.session_id
                    if collection_session
                    else None,
                )
            )
        except (  # pragma: no cover - external failure boundary
            InvalidPlanningResponseError,
            SearchProviderError,
            ModelProviderError,
            ScrapingCompositionError,
            PlanningSessionError,
            ValueError,
            RuntimeError,
        ) as error:
            if collection_session:  # pragma: no cover - production boundary
                asyncio.run(
                    service.transition(collection_session.session_id, CollectionStatus.FAILED)
                )
            print(f"Collection failed: {error}", file=sys.stderr)
            return 1
        planning_result = final_state["planning_result"]
        if planning_result is None:  # pragma: no cover - defensive checkpoint recovery
            print(
                "Collection failed: the workflow ended without a planning result",
                file=sys.stderr,
            )
            return 1
        completed_scraping_result = final_state["scraping_result"]
        if completed_scraping_result is None:
            if collection_session and isinstance(
                planning_result, ClarificationRequired
            ):  # pragma: no cover - production boundary
                asyncio.run(
                    service.transition(
                        collection_session.session_id, CollectionStatus.AWAITING_CLARIFICATION
                    )
                )
            print(planning_result.model_dump_json(indent=2))
            return 1 if isinstance(planning_result, PlanningTerminated) else 0
        print(
            "Collection progress: "
            f"sources={completed_scraping_result.statistics.sources_received} "
            f"documents={completed_scraping_result.statistics.documents_created} "
            f"status={completed_scraping_result.status}",
            file=sys.stderr,
        )
        print(completed_scraping_result.model_dump_json(indent=2))
        if collection_session:  # pragma: no cover - production boundary
            asyncio.run(
                service.record_result(collection_session.session_id, completed_scraping_result)
            )
        return 1 if completed_scraping_result.status.value in {"failed", "cancelled"} else 0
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
    if arguments.discover and isinstance(result, PlanReady):
        try:
            discovery_result = asyncio.run(
                _run_cli_discovery(
                    result,
                    settings,
                    search_provider=search_provider,
                    source_evaluator=source_evaluator,
                    reformulator=reformulator,
                )
            )
        except (
            SearchProviderError,
            ModelProviderError,
            ValueError,
        ) as error:  # pragma: no cover - external failure boundary
            print(f"Discovery failed: {error}", file=sys.stderr)
            return 1
        print(
            "Discovery progress: "
            f"iterations={discovery_result.statistics.iterations} "
            f"queries={discovery_result.statistics.queries_executed} "
            f"sources={len(discovery_result.sources)} "
            f"stop_reason={discovery_result.stop_reason}",
            file=sys.stderr,
        )
        print(discovery_result.model_dump_json(indent=2))
        return 1 if discovery_result.status.value == "failed" else 0
    print(result.model_dump_json(indent=2))
    if isinstance(result, PlanningTerminated) and result.reason == "clarification_limit_reached":
        return 1
    return 0


def entrypoint() -> None:  # pragma: no cover - installed CLI boundary
    """Run the installed console script."""
    raise SystemExit(main(persist_sessions=True))


if __name__ == "__main__":
    entrypoint()
