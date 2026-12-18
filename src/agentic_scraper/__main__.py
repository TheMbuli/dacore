"""Command-line interface for Agentic Scraper."""

import argparse
from collections.abc import Sequence

from pydantic import ValidationError

from agentic_scraper.core.logging import configure_logging
from agentic_scraper.models.requests import DatasetRequest
from agentic_scraper.workflows.request_normalization import normalize_dataset_request


def build_parser() -> argparse.ArgumentParser:
    """Build the application argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentic-scraper",
        description="Normalize a natural-language dataset request.",
    )
    parser.add_argument("query", help="Natural-language description of the required dataset.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line workflow and return a process exit code."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    configure_logging()

    try:
        request = DatasetRequest(query=arguments.query)
    except ValidationError as error:
        parser.error(error.errors()[0]["msg"])

    result = normalize_dataset_request(request)
    print(result.model_dump_json(indent=2))
    return 0


def entrypoint() -> None:
    """Run the installed console script."""
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
