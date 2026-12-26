"""Explicit real-service smoke tests for the production collection pipeline."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.real_e2e
def test_real_cli_collection_smoke() -> None:
    """Run one bounded real collection only when the operator explicitly opts in."""
    if os.environ.get("AGENTIC_SCRAPER_RUN_REAL_E2E") != "1":
        pytest.skip("set AGENTIC_SCRAPER_RUN_REAL_E2E=1 to enable external-service tests")

    command = [
        sys.executable,
        "-m",
        "agentic_scraper",
        (
            "Find public information about universities in Rwanda, including names, cities "
            "and official websites"
        ),
        "--collect",
    ]
    result = subprocess.run(  # noqa: S603 - command is a fixed test invocation
        command, capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] in {"completed", "partial"}
    assert payload["statistics"]["documents_created"] > 0
