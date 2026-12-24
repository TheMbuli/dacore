"""Bounded local read boundary for private fetcher artifacts."""

import os
import stat
from pathlib import Path

from agentic_scraper.models.scraping import DocumentReference


class LocalContentReader:
    """Read only direct regular files produced by the two existing fetchers."""

    def __init__(self, folder: Path) -> None:
        """Use a trusted private directory supplied by the composition root."""
        self.folder = folder

    def read(self, reference: DocumentReference, limit: int) -> bytes:
        """Refuse nested keys, links and devices before consuming any bytes."""
        if "/" in reference.storage_key:
            raise OSError
        fd = os.open(
            self.folder / reference.storage_key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size != reference.size_bytes:
                raise OSError
            return stream.read(limit + 1)
