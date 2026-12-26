"""Deterministic local document lifecycle, isolation and fault tests."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING
from unittest.mock import Mock
from uuid import UUID

import pytest
from pydantic import HttpUrl, ValidationError

from agentic_scraper.infrastructure.content_reader import LocalContentReader
from agentic_scraper.infrastructure.document_store import LocalDocumentStore
from agentic_scraper.interfaces.document_store import (
    DocumentConflictError,
    DocumentCorruptionError,
    DocumentNotFoundError,
    DocumentReadError,
    DocumentWriteError,
    InvalidReferenceError,
    StorageLimitError,
    StoragePolicyError,
)
from agentic_scraper.models.scraping import ChecksumAlgorithm, DocumentReference
from agentic_scraper.models.storage import StoragePolicy, StoredDocuments
from agentic_scraper.services.content_processing import ContentProcessor
from tests.unit.test_content import job

if TYPE_CHECKING:
    from pathlib import Path

    from agentic_scraper.models.content import ContentProcessingRequest


@dataclass
class Mission:
    """Private staging and immutable coordinates."""

    store: LocalDocumentStore
    source: LocalContentReader
    request: ContentProcessingRequest
    body: bytes

    def save(self) -> StoredDocuments:
        """Commit one synthetic HTTP body."""
        return asyncio.run(self.store.save(self.request, self.source))

    @property
    def folder(self) -> Path:
        """Return the trusted expected acquisition path for fault insertion."""
        return (
            self.store.policy.root
            / "runs"
            / self.store.run_id.hex
            / self.request.fetch.fetch_id.hex
        )


@pytest.fixture
def mission(tmp_path: Path) -> Mission:
    """Use a multi-chunk body without network or process-global counters."""
    body = b"D" * 70000
    (tmp_path / "fixture").write_bytes(body)
    return Mission(
        LocalDocumentStore(UUID(int=7), StoragePolicy(root=tmp_path / "storage")),
        LocalContentReader(tmp_path),
        job(body),
        body,
    )


@pytest.mark.parametrize("wrong_size", [0, 1, 70001])
def test_stream_length(mission: Mission, wrong_size: int) -> None:
    """A source that changes its length cannot present a valid receipt."""

    class Stream:
        """Simulate a bounded reader returning stale lengths."""

        def stream(self, reference: DocumentReference) -> nullcontext[BytesIO]:
            """Produce a mismatched body."""
            assert reference.size_bytes == len(mission.body)
            return nullcontext(BytesIO(b"s" * wrong_size))

    with pytest.raises(DocumentCorruptionError):
        asyncio.run(mission.store.save(mission.request, Stream()))
    assert not mission.folder.exists()


def test_derived_damage(mission: Mission) -> None:
    """An unavailable preparation must not invalidate the direct raw reader."""
    receipt = mission.save()
    result = ContentProcessor(mission.store).process(receipt.request)
    assert result.processed_content
    with pytest.raises(InvalidReferenceError):
        asyncio.run(
            mission.store.save_processed(
                result.model_copy(update={"output_bytes": result.output_bytes + 1})
            )
        )
    stored = asyncio.run(mission.store.save_processed(result))
    assert stored.prepared
    assert stored.document_id == result.processed_content.document.document_id
    assert stored.detection == result.detection
    payload = mission.store.policy.root / stored.prepared.storage_key.replace(
        "/processed", "/prepared/processed"
    )
    payload.write_bytes(b"!" * stored.prepared.size_bytes)
    with pytest.raises(DocumentCorruptionError):
        asyncio.run(mission.store.metadata(result.fetch_id))
    with pytest.raises(DocumentCorruptionError):
        asyncio.run(mission.store.load_processed(stored.prepared))
    assert asyncio.run(mission.store.get(stored.raw)) == mission.body


def test_replaced_receipt(mission: Mission) -> None:
    """Reject a well-formed receipt from another run even with its own checksum."""
    saved = mission.save()
    with pytest.raises(ValidationError, match="identity"):
        StoredDocuments.model_validate(saved.model_dump() | {"run_id": UUID(int=9)})
    with pytest.raises(ValidationError, match="outcome"):
        StoredDocuments.model_validate(saved.model_dump() | {"prepared": saved.raw})
    broken = saved.model_copy(update={"request": job(b"other")})
    with pytest.raises(ValueError, match="missing raw"):
        _ = broken.model_copy(
            update={
                "request": broken.request.model_copy(
                    update={
                        "fetch": broken.request.fetch.model_copy(update={"content_reference": None})
                    }
                )
            }
        ).raw
    for body in (
        b"broken",
        saved.model_dump_json().replace(saved.run_id.hex, UUID(int=9).hex).encode(),
    ):
        (mission.folder / "metadata.json").write_bytes(body)
        (mission.folder / "metadata.sha256").write_text(
            hashlib.sha256(body).hexdigest(), encoding="ascii"
        )
        with pytest.raises(DocumentCorruptionError):
            asyncio.run(mission.store.metadata(saved.request.fetch.fetch_id))


def test_prior_capacity(mission: Mission) -> None:
    """Count existing files across runs but preserve distinct run allowances."""
    saved = mission.save()
    total = sum(p.stat().st_size for p in mission.store.policy.root.rglob("*") if p.is_file())
    capped = mission.store.policy.model_copy(update={"max_total_bytes": total + len(mission.body)})
    other = LocalDocumentStore(UUID(int=2), capped)
    with pytest.raises(StorageLimitError):
        asyncio.run(other.save(mission.request, mission.source))
    assert asyncio.run(mission.store.get(saved.raw)) == mission.body
    outcome = ContentProcessor(mission.store).process(saved.request)
    limited = LocalDocumentStore(saved.run_id, capped.model_copy(update={"max_run_bytes": total}))
    with pytest.raises(StorageLimitError):
        asyncio.run(limited.save_processed(outcome))
    assert asyncio.run(limited.metadata(outcome.fetch_id)) == saved


def test_alternate_checksum(mission: Mission) -> None:
    """Validate an original SHA-512 digest and issue canonical SHA-256."""
    request = mission.request
    raw = request.fetch.content_reference
    assert raw
    staged = raw.model_copy(
        update={
            "checksum_algorithm": ChecksumAlgorithm.SHA512,
            "checksum": hashlib.sha512(mission.body).hexdigest(),
        }
    )
    mission.request = request.model_copy(
        update={"fetch": request.fetch.model_copy(update={"content_reference": staged})}
    )
    receipt = mission.save()
    assert receipt.raw.checksum == hashlib.sha256(mission.body).hexdigest()
    assert asyncio.run(mission.store.metadata(request.fetch.fetch_id)) == receipt


def test_late_fault(mission: Mission, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model a parent fsync error after publication with an uncertain caller outcome."""
    sync = os.fsync

    def fault(fd: int) -> None:
        if mission.folder.exists():
            raise OSError(errno.EIO, "confidential")
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fault)
        with pytest.raises(DocumentWriteError):
            mission.save()
    record = asyncio.run(mission.store.metadata(mission.request.fetch.fetch_id))
    assert asyncio.run(mission.store.get(record.raw)) == mission.body
    with pytest.raises(DocumentConflictError):
        mission.save()


def test_extra_links(mission: Mission) -> None:
    """Reject malicious quota accounting entries elsewhere in the private tree."""
    record = mission.save()
    extra = mission.folder / "link"
    for directory in (True, False):
        target = mission.folder if directory else mission.folder / "raw"
        extra.symlink_to(target, target_is_directory=directory)
        with pytest.raises(StoragePolicyError):
            mission.save()
        extra.unlink()
    assert asyncio.run(mission.store.get(record.raw)) == mission.body


def test_identity(mission: Mission) -> None:
    """Generate a stable key and a SHA-256 digest, independent of the staging name."""
    store = mission.store
    receipt = mission.save()
    ref = receipt.raw
    assert ref.checksum_algorithm == ChecksumAlgorithm.SHA256
    assert ref.checksum == hashlib.sha256(mission.body).hexdigest()
    assert ref.size_bytes == len(mission.body)
    assert "fixture" not in ref.storage_key
    assert (store.policy.root / ref.storage_key).read_bytes() == mission.body
    assert asyncio.run(store.get(ref)) == mission.body
    assert asyncio.run(store.exists(ref))
    assert receipt == asyncio.run(store.metadata(mission.request.fetch.fetch_id))
    with pytest.raises(InvalidReferenceError):
        asyncio.run(store.load_processed(ref))
    with pytest.raises(StorageLimitError):
        store.read(ref, 1)
    with pytest.raises(InvalidReferenceError):
        asyncio.run(store.get(ref.model_copy(update={"size_bytes": 1})))
    with pytest.raises(InvalidReferenceError):
        asyncio.run(store.get(ref.model_copy(update={"checksum": "a" * 64})))
    with pytest.raises(DocumentConflictError):
        mission.save()


def test_session(mission: Mission) -> None:
    """The same content and fetch UUID may be independently admitted in two runs."""
    first = mission.save()
    other = LocalDocumentStore(UUID(int=8), mission.store.policy)
    with pytest.raises(StoragePolicyError):
        asyncio.run(other.exists(first.raw))
    with pytest.raises(DocumentNotFoundError):
        asyncio.run(other.metadata(mission.request.fetch.fetch_id))
    second = asyncio.run(other.save(mission.request, mission.source))
    assert second.raw.checksum == first.raw.checksum
    assert second.raw.storage_key != first.raw.storage_key
    assert asyncio.run(other.get(second.raw)) == mission.body
    result = ContentProcessor(mission.store).process(first.request)
    with pytest.raises(StoragePolicyError):
        asyncio.run(other.save_processed(result))


@pytest.mark.parametrize(
    "key",
    [
        "../secret",
        "/etc/passwd",
        "a/../../b",
        "runs/../a/raw",
        "raw",
        "runs/{run}/../raw",
        "runs/{run}/not-a-uuid/raw",
        "runs/{run}/{fetch}/metadata.json",
        "runs/{run}/{fetch}/raw/../raw",
        "runs/{run}/{fetch}/%2e%2e",
        "runs/{run}/{fetch}/raw\\x",
    ],
)
def test_traversal(mission: Mission, key: str) -> None:
    """Reject forged keys even when ordinary Pydantic validation was skipped."""
    receipt = mission.save()
    supplied = key.format(run=receipt.run_id.hex, fetch=receipt.request.fetch.fetch_id.hex)
    forged = receipt.raw.model_copy(update={"storage_key": supplied})
    with pytest.raises((InvalidReferenceError, StoragePolicyError)):
        asyncio.run(mission.store.get(forged))
    assert asyncio.run(mission.store.get(receipt.raw)) == mission.body


def test_absence(mission: Mission) -> None:
    """Separate cache misses from damage to published artifacts."""
    ref = DocumentReference(
        storage_key=f"runs/{mission.store.run_id.hex}/{mission.request.fetch.fetch_id.hex}/raw",
        size_bytes=len(mission.body),
        checksum_algorithm=ChecksumAlgorithm.SHA256,
        checksum=hashlib.sha256(mission.body).hexdigest(),
    )
    assert not asyncio.run(mission.store.exists(ref))
    with pytest.raises(DocumentNotFoundError):
        asyncio.run(mission.store.get(ref))
    receipt = mission.save()
    fabricated = receipt.raw.model_copy(
        update={"storage_key": receipt.raw.storage_key.replace("/raw", "/processed")}
    )
    assert not asyncio.run(mission.store.exists(fabricated))
    assert not asyncio.run(
        mission.store.exists(
            receipt.raw.model_copy(
                update={
                    "storage_key": ref.storage_key.replace(
                        mission.request.fetch.fetch_id.hex, UUID(int=0).hex
                    )
                }
            )
        )
    )


@pytest.mark.parametrize("member", ["raw", "metadata.json", "metadata.sha256"])
@pytest.mark.parametrize(
    "damage", ["removed", "truncated", "same_size", "expanded", "symlink", "hardlink"]
)
def test_tamper(mission: Mission, member: str, damage: str) -> None:
    """Treat missing, changed and aliased members as integrity incidents."""
    receipt = mission.save()
    target = mission.folder / member
    content = target.read_bytes()
    target.unlink()
    if damage == "symlink":
        target.symlink_to(mission.source.folder / "fixture")
    elif damage == "hardlink":
        target.hardlink_to(mission.source.folder / "fixture")
    elif damage != "removed":
        target.write_bytes(
            {"truncated": b"", "same_size": b"x" * len(content), "expanded": content + b"x"}[damage]
        )
    expected = StoragePolicyError if damage in {"symlink", "hardlink"} else DocumentCorruptionError
    with pytest.raises(expected):
        asyncio.run(mission.store.exists(receipt.raw))
    with pytest.raises(expected):
        asyncio.run(mission.store.metadata(mission.request.fetch.fetch_id))


@pytest.mark.parametrize("where", ["root", "runs", "session", "fetch"])
def test_linked_ancestor(mission: Mission, where: str) -> None:
    """No operation may traverse an intermediate link."""
    receipt = mission.save()
    path = {
        "root": mission.store.policy.root,
        "runs": mission.folder.parent.parent,
        "session": mission.folder.parent,
        "fetch": mission.folder,
    }[where]
    moved = path.with_name("moved")
    path.rename(moved)
    path.symlink_to(moved, target_is_directory=True)
    with pytest.raises(StoragePolicyError):
        asyncio.run(mission.store.get(receipt.raw))
    with pytest.raises(StoragePolicyError):
        mission.save()


@pytest.mark.parametrize(
    "limit", ["max_document_bytes", "max_total_bytes", "max_run_bytes", "reserve_bytes"]
)
def test_caps(mission: Mission, limit: str) -> None:
    """Reject exhausted disk and byte quotas with no visible artifact."""
    value = 10**20 if limit == "reserve_bytes" else len(mission.body) - 1
    mission.store = LocalDocumentStore(
        mission.store.run_id, mission.store.policy.model_copy(update={limit: value})
    )
    with pytest.raises(StorageLimitError):
        mission.save()
    assert not mission.folder.exists()
    assert not list(mission.store.policy.root.rglob(".stage-*"))
    assert (mission.source.folder / "fixture").read_bytes() == mission.body


def test_mismatch(mission: Mission) -> None:
    """Refuse altered staging bytes and incomplete successful input."""
    path = mission.source.folder / "fixture"
    path.write_bytes(b"0" * len(mission.body))
    with pytest.raises(DocumentCorruptionError):
        mission.save()
    assert not mission.folder.exists()
    assert not list(mission.store.policy.root.rglob(".stage-*"))
    path.unlink()
    with pytest.raises(DocumentWriteError):
        mission.save()
    url = HttpUrl("https://user:private@example.org/data")
    fetch = mission.request.fetch.model_copy(update={"original_url": url})
    mission.request = mission.request.model_copy(update={"fetch": fetch})
    with pytest.raises(StoragePolicyError):
        mission.save()


def test_atomic_failure(mission: Mission, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the final rename with all members staged."""
    error = OSError(errno.ENOSPC, "sensitive source")
    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", Mock(side_effect=error))
        with pytest.raises(StorageLimitError) as caught:
            mission.save()
        assert not str(caught.value)
    assert not mission.folder.exists()
    assert not list(mission.store.policy.root.rglob(".stage-*"))
    receipt = mission.save()
    result = ContentProcessor(mission.store).process(receipt.request)
    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", Mock(side_effect=OSError(errno.EIO, "private")))
        with pytest.raises(DocumentWriteError):
            asyncio.run(mission.store.save_processed(result))
    assert not list(mission.folder.glob(".stage-*"))
    assert asyncio.run(mission.store.metadata(result.fetch_id)) == receipt
    assert asyncio.run(mission.store.get(receipt.raw)) == mission.body


def test_concurrent(mission: Mission) -> None:
    """Competing instances must never replace another successful writer."""

    async def run() -> None:
        workers = [LocalDocumentStore(mission.store.run_id, mission.store.policy) for _ in range(6)]
        results = await asyncio.gather(
            *(worker.save(mission.request, mission.source) for worker in workers),
            return_exceptions=True,
        )
        winners = [r for r in results if isinstance(r, StoredDocuments)]
        assert len(winners) == 1
        assert sum(isinstance(r, DocumentConflictError) for r in results) == len(workers) - 1
        assert await workers[0].get(winners[0].raw) == mission.body
        assert not list(mission.folder.parent.glob(".stage-*"))

    asyncio.run(run())


def test_private_root(mission: Mission) -> None:
    """Reject a shared directory and noncanonical roots."""
    mission.store.policy.root.mkdir(mode=0o700)
    mission.store.policy.root.chmod(0o755)
    with pytest.raises(StoragePolicyError):
        mission.save()
    bad = StoragePolicy(root=mission.store.policy.root / ".." / "other")
    with pytest.raises(StoragePolicyError):
        asyncio.run(
            LocalDocumentStore(mission.store.run_id, bad).save(mission.request, mission.source)
        )
    with pytest.raises(ValidationError):
        StoragePolicy(max_document_bytes=0)


def test_read_error(mission: Mission, monkeypatch: pytest.MonkeyPatch) -> None:
    """Suppress sensitive errors at the read boundary."""
    receipt = mission.save()
    monkeypatch.setattr(os, "fstat", Mock(side_effect=OSError(errno.EIO, "secret")))
    with pytest.raises(DocumentReadError) as raised:
        asyncio.run(mission.store.get(receipt.raw))
    monkeypatch.undo()
    assert "secret" not in str(raised.value)
