"""Session-bound local storage for immutable collection evidence."""

import asyncio
import fcntl
import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO
from uuid import UUID

from pydantic import HttpUrl, ValidationError

from agentic_scraper.infrastructure.storage_io import (
    MANIFEST_LIMIT,
    Transaction,
    directory,
    exists_at,
    load,
    root,
    translate,
    verify_member,
)
from agentic_scraper.interfaces.document_store import (
    ArtifactSource,
    DocumentConflictError,
    DocumentCorruptionError,
    DocumentNotFoundError,
    DocumentStoreError,
    InvalidReferenceError,
    StorageLimitError,
    StoragePolicyError,
)
from agentic_scraper.models.content import (
    ContentProcessingRequest,
    ContentProcessingResult,
    ProcessedContent,
)
from agentic_scraper.models.scraping import (
    UNVERIFIED_TYPE,
    ChecksumAlgorithm,
    DocumentReference,
    FetchMethod,
    FetchResult,
    FetchStatus,
)
from agentic_scraper.models.storage import StoragePolicy, StoredDocuments

LOG = logging.getLogger(__name__)
KEY_SEGMENTS = 4


def safe_url(url: HttpUrl) -> HttpUrl:
    """Keep origin and path without authority credentials, queries or fragments."""
    if url.username is not None or url.password is not None:
        raise StoragePolicyError
    return HttpUrl(str(url).split("#", 1)[0].split("?", 1)[0])


def sanitized(fetch: FetchResult) -> FetchResult:
    """Persist only allowlisted acquisition diagnostics and URL components."""
    if fetch.status != FetchStatus.SUCCEEDED or not fetch.content_reference or not fetch.final_url:
        raise InvalidReferenceError
    if fetch.fetch_method == FetchMethod.BROWSER and not fetch.initial_content_reference:
        raise InvalidReferenceError
    return fetch.model_copy(
        update={
            "original_url": safe_url(fetch.original_url),
            "final_url": safe_url(fetch.final_url),
            "redirect_chain": tuple(safe_url(url) for url in fetch.redirect_chain),
            "warnings": tuple(
                dict.fromkeys(
                    w if w == UNVERIFIED_TYPE else "Acquisition warning." for w in fetch.warnings
                )
            ),
        }
    )


def checksum(data: bytes) -> str:
    """Compute a canonical digest of the exact stored representation."""
    return hashlib.sha256(data).hexdigest()


def write_receipt(tx: Transaction, receipt: StoredDocuments) -> None:
    """Include bounded versioned metadata and its digest in the same atomic publication."""
    data = receipt.model_dump_json().encode()
    if len(data) > MANIFEST_LIMIT:
        raise StorageLimitError
    digest = tx.write("metadata.json", BytesIO(data), len(data)).encode()
    tx.write("metadata.sha256", BytesIO(digest), len(digest))


def read_receipt(folder: int) -> StoredDocuments:
    """Validate the manifest before trusting any of its values."""
    data = load(folder, "metadata.json", MANIFEST_LIMIT)
    if checksum(data).encode() != load(folder, "metadata.sha256", 64):
        raise DocumentCorruptionError
    try:
        return StoredDocuments.model_validate_json(data)
    except ValidationError:
        raise DocumentCorruptionError from None


def validate_prepared(record: StoredDocuments, content: ProcessedContent) -> None:
    """Bind processing evidence to the exact promoted bytes and HTTP provenance."""
    fetch = record.request.fetch
    document = content.document
    if (
        (record.document_id is not None and document.document_id != record.document_id)
        or document.fetch_id != fetch.fetch_id
        or document.source_id != fetch.source_id
        or document.original_url != fetch.original_url
        or document.final_url != fetch.final_url
        or document.retrieved_at != fetch.retrieved_at
        or content.method != fetch.fetch_method
        or document.raw_document != record.raw
        or document.processed_document != record.rendered
        or not fetch.content_reference
        or content.sha256 != fetch.content_reference.checksum
    ):
        raise InvalidReferenceError


@dataclass(frozen=True, slots=True)
class LocalDocumentStore:
    """Publish once per fetch and stage using Linux directory descriptors and flock."""

    run_id: UUID
    policy: StoragePolicy

    def __post_init__(self) -> None:
        """Freeze the authority and resolve relative configuration once."""
        if not isinstance(self.run_id, UUID):
            raise StoragePolicyError
        object.__setattr__(
            self, "policy", self.policy.model_copy(update={"root": self.policy.root.absolute()})
        )

    @contextmanager
    def _scope(self, *, writing: bool = False) -> Iterator[tuple[int, int]]:
        """Protect capacity checks and publication across cooperating processes."""
        try:
            with root(self.policy.root, writing=writing) as base:
                fcntl.flock(base, fcntl.LOCK_EX if writing else fcntl.LOCK_SH)
                with (
                    directory(base, "runs", create=writing) as runs,
                    directory(runs, self.run_id.hex, create=writing) as run,
                ):
                    yield base, run
        except DocumentStoreError:
            raise
        except OSError as exc:
            translate(exc, writing=writing)
        except (ValueError, RecursionError, OverflowError):
            raise InvalidReferenceError from None

    def _identify(self, reference: DocumentReference) -> tuple[UUID, str]:
        """Validate opaque reference grammar and scope before inspecting the root."""
        key = reference.storage_key
        parts = key.split("/")
        if (
            len(parts) != KEY_SEGMENTS
            or parts[0] != "runs"
            or parts[-1] not in {"raw", "rendered", "processed"}
        ):
            raise InvalidReferenceError
        if parts[1] != self.run_id.hex:
            raise StoragePolicyError
        try:
            fetch_id = UUID(hex=parts[2])
        except ValueError:
            raise InvalidReferenceError from None
        if (
            fetch_id.hex != parts[2]
            or not reference.checksum
            or reference.checksum_algorithm != ChecksumAlgorithm.SHA256
        ):
            raise InvalidReferenceError
        return fetch_id, parts[-1]

    def _artifact(self, folder: int, role: str, reference: DocumentReference, limit: int) -> bytes:
        """Refuse oversized, incomplete and corrupt files before exposing their bytes."""
        if reference.size_bytes > min(limit, self.policy.max_document_bytes):
            raise StorageLimitError
        data = load(folder, role, reference.size_bytes)
        if len(data) != reference.size_bytes or checksum(data) != reference.checksum:
            raise DocumentCorruptionError
        return data

    def _inspect(self, folder: int, fetch_id: UUID, *, latest: bool = True) -> StoredDocuments:
        """Correlate the optional processing record with the immutable original."""
        record = read_receipt(folder)
        if (
            record.run_id != self.run_id
            or record.request.fetch.fetch_id != fetch_id
            or record.processing_status
        ):
            raise DocumentCorruptionError
        if latest:
            for stage in ("prepared", "failure"):
                if exists_at(folder, stage):
                    with directory(folder, stage) as child:
                        outcome = read_receipt(child)
                        if (
                            outcome.request != record.request
                            or outcome.run_id != self.run_id
                            or not outcome.processing_status
                            or bool(outcome.prepared) != (stage == "prepared")
                        ):
                            raise DocumentCorruptionError
                        return outcome
        return record

    def _verify(self, folder: int, record: StoredDocuments) -> None:
        """Check every committed representation before suggesting reuse."""
        for name, ref in record.artifacts().items():
            if ref.size_bytes > self.policy.max_document_bytes:
                raise StorageLimitError
            if name == "processed":
                with directory(folder, "prepared") as child:
                    verify_member(child, name, ref.size_bytes, ref.checksum or "")
            else:
                verify_member(folder, name, ref.size_bytes, ref.checksum or "")

    def read(self, reference: DocumentReference, limit: int) -> bytes:
        """Read a bounded artifact for the synchronous preparation port."""
        fetch_id, role = self._identify(reference)
        with self._scope() as (_, run), directory(run, fetch_id.hex) as folder:
            record = self._inspect(folder, fetch_id, latest=role == "processed")
            expected = record.artifacts().get(role)
            if expected is None:
                raise DocumentNotFoundError
            if reference != expected:
                raise InvalidReferenceError
            if role == "processed":
                with directory(folder, "prepared") as child:
                    return self._artifact(child, role, reference, limit)
            return self._artifact(folder, role, reference, limit)

    async def get(self, reference: DocumentReference) -> bytes:
        """Read off the calling event loop."""
        return await asyncio.to_thread(self.read, reference, self.policy.max_document_bytes)

    async def exists(self, reference: DocumentReference) -> bool:
        """Validate integrity instead of treating a corrupt object as a cache hit."""
        try:
            await self.get(reference)
        except DocumentNotFoundError:
            return False
        return True

    async def load_processed(self, reference: DocumentReference) -> ProcessedContent:
        """Rehydrate a validated preparation outside graph state."""
        fetch_id, role = self._identify(reference)
        if role != "processed":
            raise InvalidReferenceError
        data = await self.get(reference)
        record = await self.metadata(fetch_id)
        try:
            content = await asyncio.to_thread(ProcessedContent.model_validate_json, data)
            validate_prepared(record, content)
        except (ValueError, InvalidReferenceError):
            raise DocumentCorruptionError from None
        return content

    def _resume(self, fetch_id: UUID) -> StoredDocuments:
        """Recover the latest correlated snapshot."""
        if not isinstance(fetch_id, UUID):
            raise InvalidReferenceError
        with self._scope() as (_, run), directory(run, fetch_id.hex) as folder:
            record = self._inspect(folder, fetch_id)
            self._verify(folder, record)
            return record

    async def metadata(self, fetch_id: UUID) -> StoredDocuments:
        """Return only validated metadata, suitable for resumption."""
        return await asyncio.to_thread(self._resume, fetch_id)

    def _reference(
        self, fetch_id: UUID, role: str, stream: BinaryIO, ref: DocumentReference, tx: Transaction
    ) -> DocumentReference:
        """Generate storage coordinates exclusively from authorized identifiers."""
        if ref.size_bytes > self.policy.max_document_bytes:
            raise StorageLimitError
        digest = tx.write(role, stream, ref.size_bytes)
        return DocumentReference(
            storage_key=f"runs/{self.run_id.hex}/{fetch_id.hex}/{role}",
            size_bytes=ref.size_bytes,
            content_type=ref.content_type,
            checksum=digest,
            checksum_algorithm=ChecksumAlgorithm.SHA256,
        )

    def _promote(
        self, request: ContentProcessingRequest, source: ArtifactSource
    ) -> StoredDocuments:
        """Keep both representations hidden until the receipt can be validated."""
        try:
            request = ContentProcessingRequest.model_validate(request.model_dump())
        except ValueError:
            raise InvalidReferenceError from None
        fetch = sanitized(request.fetch)
        with self._scope(writing=True) as (base, run):
            tx = Transaction(base, run, self.policy)
            with tx.publish(run, fetch.fetch_id.hex):
                refs: dict[str, DocumentReference] = {}
                for role, ref in (
                    ("raw", fetch.initial_content_reference or fetch.content_reference),
                    (
                        "rendered",
                        fetch.content_reference if fetch.initial_content_reference else None,
                    ),
                ):
                    if ref:
                        with source.stream(ref) as stream:
                            stored = self._reference(fetch.fetch_id, role, stream, ref, tx)
                            if ref.checksum_algorithm and ref.checksum:
                                if ref.checksum_algorithm != ChecksumAlgorithm.SHA256:
                                    verify_member(
                                        tx.fd,
                                        role,
                                        ref.size_bytes,
                                        ref.checksum,
                                        ref.checksum_algorithm.value,
                                    )
                                elif stored.checksum != ref.checksum:
                                    raise DocumentCorruptionError
                            refs[role] = stored
                updated = fetch.model_copy(
                    update={
                        "content_reference": refs.get("rendered", refs["raw"]),
                        "initial_content_reference": refs["raw"] if "rendered" in refs else None,
                    }
                )
                bound = ContentProcessingRequest(request_id=request.request_id, fetch=updated)
                receipt = StoredDocuments(run_id=self.run_id, request=bound)
                write_receipt(tx, receipt)
        return receipt

    async def save(
        self, request: ContentProcessingRequest, source: ArtifactSource
    ) -> StoredDocuments:
        """Publish one acquisition and preserve the original staging files."""
        record = await asyncio.to_thread(self._promote, request, source)
        LOG.info(
            "stored run=%s fetch=%s source=%s bytes=%d",
            self.run_id,
            request.fetch.fetch_id,
            request.fetch.source_id,
            record.raw.size_bytes,
        )
        return record

    def _commit_result(self, result: ContentProcessingResult) -> StoredDocuments:
        """Verify provenance, allow recovery after failure and never overwrite success."""
        try:
            result = ContentProcessingResult.model_validate(result.model_dump())
        except ValueError:
            raise InvalidReferenceError from None
        content = result.processed_content
        if content:
            self._identify(content.document.raw_document)
        with (
            self._scope(writing=True) as (base, run),
            directory(run, result.fetch_id.hex) as folder,
        ):
            record = self._inspect(folder, result.fetch_id)
            fetch = record.request.fetch
            if (
                record.request.request_id != result.request_id
                or fetch.source_id != result.source_id
            ):
                raise StoragePolicyError
            self._verify(folder, record)
            if record.prepared:
                raise DocumentConflictError
            tx = Transaction(base, run, self.policy)
            with tx.publish(folder, "prepared" if content else "failure"):
                ref = None
                if content:
                    validate_prepared(record, content)
                    payload = content.model_dump_json().encode()
                    if len(payload) != result.output_bytes:
                        raise InvalidReferenceError
                    data = DocumentReference(
                        storage_key="processed",
                        size_bytes=len(payload),
                        content_type="application/json",
                    )
                    ref = self._reference(fetch.fetch_id, "processed", BytesIO(payload), data, tx)
                receipt = StoredDocuments(
                    run_id=self.run_id,
                    request=record.request,
                    processing_status=result.status,
                    prepared=ref,
                    document_id=content.document.document_id if content else None,
                    detection=result.detection,
                    warnings=result.warnings,
                    errors=result.errors,
                )
                write_receipt(tx, receipt)
        return receipt

    async def save_processed(self, result: ContentProcessingResult) -> StoredDocuments:
        """Publish the derived representation separately from the raw acquisition."""
        receipt = await asyncio.to_thread(self._commit_result, result)
        LOG.info(
            "processed run=%s fetch=%s source=%s status=%s bytes=%d",
            self.run_id,
            result.fetch_id,
            result.source_id,
            result.status,
            result.output_bytes,
        )
        return receipt
