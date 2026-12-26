"""Bounded local read boundary for private fetcher artifacts."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from agentic_scraper.infrastructure.storage_io import root
from agentic_scraper.models.scraping import DocumentReference


class LocalContentReader:
    """Read only direct regular files produced by the two existing fetchers."""

    def __init__(self, folder: Path) -> None:
        """Use a trusted private directory supplied by the composition root."""
        self.folder = folder

    @contextmanager
    def stream(self, reference: DocumentReference) -> Iterator[BinaryIO]:
        """Open an existing artifact under the trusted staging directory."""
        if (
            "/" in reference.storage_key
            or "\\" in reference.storage_key
            or reference.storage_key in {".", ".."}
        ):
            raise OSError
        with root(self.folder, writing=False) as parent:
            fd = os.open(
                reference.storage_key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size != reference.size_bytes
            ):
                raise OSError
            yield stream

    def read(self, reference: DocumentReference, limit: int) -> bytes:
        """Consume up to the processor ceiling plus one sentinel byte."""
        with self.stream(reference) as stream:
            return stream.read(limit + 1)
