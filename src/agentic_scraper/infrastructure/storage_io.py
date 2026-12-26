"""Descriptor-relative POSIX primitives for immutable local bundles."""

import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, Never
from uuid import uuid4

from agentic_scraper.interfaces.document_store import (
    DocumentConflictError,
    DocumentCorruptionError,
    DocumentNotFoundError,
    DocumentReadError,
    DocumentWriteError,
    StorageLimitError,
    StoragePolicyError,
)
from agentic_scraper.models.storage import StoragePolicy

CHUNK = 65536
MANIFEST_LIMIT = 131072
FILES = ("raw", "rendered", "processed", "metadata.json", "metadata.sha256")


def translate(error: OSError, *, writing: bool) -> Never:
    """Do not expose operating system paths or raw error details."""
    if not writing and isinstance(error, FileNotFoundError):
        raise DocumentNotFoundError from None
    if error.errno in {errno.ENOSPC, errno.EDQUOT, errno.EFBIG}:
        raise StorageLimitError from None
    if error.errno in {errno.ENOTDIR, errno.ELOOP, errno.EISDIR, errno.EACCES, errno.EPERM}:
        raise StoragePolicyError from None
    if writing:
        raise DocumentWriteError from None
    raise DocumentReadError from None


@contextmanager
def directory(parent: int, name: str, *, create: bool = False) -> Iterator[int]:
    """Open one generated path component, never following a symbolic link."""
    if create:
        with suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=parent)
            os.fsync(parent)
    fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def root(path: Path, *, writing: bool) -> Iterator[int]:
    """Walk from the filesystem root without resolving untrusted symlinks."""
    absolute = path.absolute()
    if not absolute.name or ".." in absolute.parts:
        raise StoragePolicyError
    fd = os.open("/", os.O_DIRECTORY | os.O_RDONLY)
    try:
        for component in absolute.parts[1:]:
            if writing:
                with suppress(FileExistsError):
                    os.mkdir(component, 0o700, dir_fd=fd)
                    os.fsync(fd)
            child = os.open(component, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise StoragePolicyError
        yield fd
    finally:
        os.close(fd)


def exists_at(folder: int, name: str) -> bool:
    """Reject aliases and unexpected entry types."""
    try:
        item = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(item.st_mode):
        raise StoragePolicyError
    return True


def regular(fd: int) -> int:
    """Check for links, devices and non-regular objects."""
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise StoragePolicyError
    return info.st_size


@contextmanager
def member(folder: int, name: str, limit: int) -> Iterator[BinaryIO]:
    """Check type and size on the same descriptor used for reads."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=folder)
    except FileNotFoundError:
        raise DocumentCorruptionError from None
    with os.fdopen(fd, "rb") as stream:
        size = regular(fd)
        if size > limit:
            raise DocumentCorruptionError
        yield stream
        if regular(fd) != size or stream.tell() != size:
            raise DocumentCorruptionError


def load(folder: int, name: str, limit: int) -> bytes:
    """Materialize a bounded representation on explicit demand."""
    with member(folder, name, limit) as stream:
        return stream.read(limit + 1)


def verify_member(
    folder: int, name: str, size: int, digest: str, algorithm: str = "sha256"
) -> None:
    """Hash the file in constant memory for metadata-only operations."""
    with member(folder, name, size) as stream:
        hasher = hashlib.new(algorithm)
        remaining = size
        while remaining:
            block = stream.read(min(CHUNK, remaining))
            if not block:
                raise DocumentCorruptionError
            remaining -= len(block)
            hasher.update(block)
        if hasher.hexdigest() != digest:
            raise DocumentCorruptionError


def usage(folder: int) -> int:
    """Count logical file sizes under the exclusive writer lock."""

    def fail(error: OSError) -> Never:
        raise error

    total = 0
    for _, dirs, files, fd in os.fwalk(".", dir_fd=folder, follow_symlinks=False, onerror=fail):
        for name in dirs:
            if not exists_at(fd, name):
                raise StoragePolicyError
        for name in files:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise StoragePolicyError
            total += info.st_size
    return total


class Transaction:
    """One private staging directory and one atomic namespace change."""

    def __init__(self, root_fd: int, run_fd: int, policy: StoragePolicy) -> None:
        """Compute remaining capacity once under the shared root lock."""
        self.root = root_fd
        self.policy = policy
        self.remaining = min(
            policy.max_total_bytes - usage(root_fd), policy.max_run_bytes - usage(run_fd)
        )
        self.fd = -1

    def reserve(self, size: int) -> None:
        """Check the live free-space floor and logical quotas."""
        disk = os.fstatvfs(self.root)
        if (
            size > self.remaining
            or disk.f_bavail * disk.f_frsize - size < self.policy.reserve_bytes
        ):
            raise StorageLimitError
        self.remaining -= size

    def write(self, name: str, stream: BinaryIO, size: int) -> str:
        """Hash bounded chunks and verify the staged file by reading it back."""
        self.reserve(size)
        fd = os.open(
            name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd
        )
        with os.fdopen(fd, "w+b") as file:
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                block = stream.read(min(CHUNK, remaining))
                if not block or len(block) > remaining:
                    raise DocumentCorruptionError
                file.write(block)
                digest.update(block)
                remaining -= len(block)
            if stream.read(1):
                raise DocumentCorruptionError
            file.flush()
            os.fsync(fd)
            file.seek(0)
            if (
                regular(fd) != size
                or hashlib.file_digest(file, "sha256").digest() != digest.digest()
            ):
                raise DocumentWriteError
            return digest.hexdigest()

    @contextmanager
    def publish(self, parent: int, name: str) -> Iterator[None]:
        """Publish data and receipt together and clean only this operation's files."""
        if exists_at(parent, name):
            raise DocumentConflictError
        stage = f".stage-{uuid4().hex}"
        os.mkdir(stage, 0o700, dir_fd=parent)
        committed = False
        try:
            with directory(parent, stage) as folder:
                self.fd = folder
                try:
                    yield
                    os.fsync(folder)
                    os.rename(stage, name, src_dir_fd=parent, dst_dir_fd=parent)
                    committed = True
                    os.fsync(parent)
                finally:
                    if not committed:
                        for member in FILES:
                            with suppress(FileNotFoundError):
                                os.unlink(member, dir_fd=folder)
        finally:
            if not committed:
                os.rmdir(stage, dir_fd=parent)
