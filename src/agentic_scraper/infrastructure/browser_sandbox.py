"""Disposable Linux renderer boundary with no external network interfaces."""

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from agentic_scraper.models.access import BrowserPolicy
from agentic_scraper.models.scraping import ScrapingErrorCode as Code

ROOT = Path("/opt/dacore-renderer/rootfs")
LAUNCHER = Path("/usr/bin/bwrap")


class RenderError(RuntimeError):
    """Carry only a safe classification out of the renderer."""

    def __init__(self, code: Code) -> None:
        """Discard raw browser diagnostics."""
        super().__init__(code.value)
        self.code = code


class Renderer(Protocol):
    """Trusted offline boundary for a single HTML snapshot."""

    def available(self) -> bool:
        """Require a disposable sandbox."""
        ...

    async def render(self, html: bytes, policy: BrowserPolicy) -> bytes:
        """Return a bounded DOM snapshot and release all browser resources."""
        ...


def command() -> tuple[str, ...]:
    """Use a dedicated immutable image, fresh mounts and mandatory namespaces."""
    return (
        str(LAUNCHER),
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--uid",
        "65534",
        "--gid",
        "65534",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        str(ROOT),
        "/",
        "--ro-bind",
        str(Path(__file__).with_name("browser_worker.py")),
        "/worker.py",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "134217728",
        "--tmpfs",
        "/work",
        "--setenv",
        "HOME",
        "/work",
        "--setenv",
        "TMPDIR",
        "/work",
        "--setenv",
        "PLAYWRIGHT_BROWSERS_PATH",
        "/browsers",
        "--chdir",
        "/work",
        "/venv/bin/python",
        "-I",
        "/worker.py",
    )


async def exchange(process: asyncio.subprocess.Process, payload: bytes, limit: int) -> bytes:
    """Bound the pipe before assembling an untrusted response."""
    if process.stdin is None or process.stdout is None:
        raise RenderError(Code.INTERNAL_ERROR)
    process.stdin.write(payload)
    await process.stdin.drain()
    process.stdin.close()
    output = bytearray()
    while block := await process.stdout.read(65536):
        if len(output) + len(block) > limit:
            raise RenderError(Code.RESPONSE_TOO_LARGE)
        output.extend(block)
    status = await process.wait()
    if status:
        raise RenderError(
            {
                2: Code.SECURITY_BLOCKED,
                3: Code.TIMEOUT,
                4: Code.INVALID_CONTENT,
                5: Code.RESPONSE_TOO_LARGE,
                6: Code.BROWSER_UNAVAILABLE,
            }.get(status, Code.INTERNAL_ERROR)
        )
    return bytes(output)


def bounded_host() -> bool:
    """Require explicit finite controller ceilings for the renderer service."""
    try:
        root = Path("/sys/fs/cgroup")
        return (
            all(
                int((root / name).read_text(encoding="ascii")) > 0
                for name in ("memory.max", "pids.max")
            )
            and int((root / "cpu.max").read_text(encoding="ascii").split()[0]) > 0
        )
    except (ValueError, OSError, IndexError):
        return False


class OfflineSandbox:
    """Launch a single-use browser in a private PID and network namespace."""

    def available(self) -> bool:
        """Require an externally provisioned root filesystem."""
        return (
            bounded_host()
            and LAUNCHER.is_file()
            and (ROOT / "venv/bin/python").is_file()
            and (ROOT / "browsers").is_dir()
        )

    async def render(self, html: bytes, policy: BrowserPolicy) -> bytes:
        """Kill the namespace supervisor and reap on cancellation or overflow."""
        if not self.available() or not policy.enabled:
            raise RenderError(Code.SECURITY_BLOCKED)
        data = json.dumps(policy.model_dump(exclude={"enabled"})).encode() + b"\n" + html
        if len(html) > policy.max_html_bytes:
            raise RenderError(Code.RESPONSE_TOO_LARGE)
        process = await asyncio.create_subprocess_exec(
            *command(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={},
            close_fds=True,
        )
        try:
            async with asyncio.timeout(policy.total_seconds):
                return await exchange(process, data, policy.max_html_bytes)
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                if process.stdin is not None:
                    process.stdin.close()
                if process.stdout is not None:
                    while await process.stdout.read(65536):
                        pass
                await process.wait()
