import hashlib
import os
import threading
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from app.annotation.sources import (
    PROJECT_ROOT,
    SUPPORTED_SUFFIXES,
    SourceDocumentError,
    load_source_bytes,
)
from app.pipeline.service import DocumentProcessingService
from app.review.extractions import ExtractionRepository
from app.validation.extraction import ExtractionRecord

MAX_UPLOAD_SIZE_MB = 20
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
_PROCESSING_LOCKS: weakref.WeakValueDictionary[str, threading.Lock] = (
    weakref.WeakValueDictionary()
)
_PROCESSING_LOCKS_GUARD = threading.Lock()


class UploadValidationError(ValueError):
    """Raised when an uploaded document fails validation."""


class UploadStorageError(RuntimeError):
    """Raised when an uploaded source cannot be stored safely."""


class UploadStorageConflictError(UploadStorageError):
    """Raised when a content-addressed source path conflicts with other data."""


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    document_id: str
    sha256: str
    duplicate_content: bool


@dataclass(frozen=True)
class UploadProcessingOutcome:
    record: ExtractionRecord
    reused_existing_record: bool


class DocumentProcessor(Protocol):
    def process_bytes(self, filename: str, content: bytes) -> ExtractionRecord: ...


def save_uploaded_source(
    filename: str,
    content: bytes,
    *,
    raw_directory: Path | None = None,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> StoredUpload:
    if not isinstance(content, bytes) or not content:
        raise UploadValidationError("The uploaded document is empty.")
    if max_size_bytes <= 0:
        raise ValueError("max_size_bytes must be positive.")
    if len(content) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"The upload exceeds the {limit_mb:g} MiB size limit."
        )

    try:
        source = load_source_bytes(filename, content)
    except SourceDocumentError as exc:
        raise UploadValidationError(str(exc)) from exc

    directory = (raw_directory or PROJECT_ROOT / "data" / "raw").resolve()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        existing_duplicate = _find_duplicate(directory, source.sha256)
    except OSError as exc:
        raise UploadStorageError(
            "The local source directory could not be inspected or created."
        ) from exc
    if existing_duplicate is not None:
        return StoredUpload(
            path=existing_duplicate,
            document_id=source.document_id,
            sha256=source.sha256,
            duplicate_content=True,
        )

    suffix = Path(filename).suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    output_path = directory / f"{source.document_id}{suffix}"
    if output_path.is_symlink():
        raise UploadStorageConflictError(
            "The destination source path is a symbolic link; no file was written."
        )
    if output_path.exists():
        if _file_sha256(output_path) == source.sha256:
            return StoredUpload(
                path=output_path,
                document_id=source.document_id,
                sha256=source.sha256,
                duplicate_content=True,
            )
        raise UploadStorageConflictError(
            "The content-addressed source path already exists with different content."
        )

    created = False
    try:
        with output_path.open("xb") as output:
            created = True
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
    except FileExistsError as exc:
        if output_path.is_file() and not output_path.is_symlink():
            try:
                if _file_sha256(output_path) == source.sha256:
                    return StoredUpload(
                        path=output_path,
                        document_id=source.document_id,
                        sha256=source.sha256,
                        duplicate_content=True,
                    )
            except OSError:
                pass
        raise UploadStorageConflictError(
            "The content-addressed source path was created concurrently; retry the upload."
        ) from exc
    except OSError as exc:
        if created:
            try:
                output_path.unlink()
            except OSError as cleanup_error:
                raise UploadStorageError(
                    "Saving failed and the incomplete source could not be removed; "
                    f"inspect {output_path.name} before retrying."
                ) from cleanup_error
        raise UploadStorageError("The uploaded source could not be saved locally.") from exc

    return StoredUpload(
        path=output_path,
        document_id=source.document_id,
        sha256=source.sha256,
        duplicate_content=False,
    )


def process_uploaded_source(
    upload: StoredUpload,
    *,
    processor: DocumentProcessor | None = None,
) -> ExtractionRecord:
    try:
        content = upload.path.read_bytes()
    except OSError as exc:
        raise UploadStorageError(
            "The stored source could not be read for processing."
        ) from exc
    if hashlib.sha256(content).hexdigest() != upload.sha256:
        raise UploadStorageError(
            "The stored source changed after upload; processing was stopped."
        )

    active_processor = processor or DocumentProcessingService()
    record = active_processor.process_bytes(upload.path.name, content)
    if record.document_id != upload.document_id:
        raise UploadStorageError(
            "The processed document identity did not match the stored source."
        )
    return record


def process_or_reuse_uploaded_source(
    upload: StoredUpload,
    *,
    processor: DocumentProcessor | None = None,
    extraction_repository: ExtractionRepository | None = None,
) -> UploadProcessingOutcome:
    with _processing_lock(upload.document_id):
        if upload.duplicate_content:
            repository = extraction_repository or ExtractionRepository()
            existing_records = [
                artifact.record
                for artifact in repository.list_records()
                if artifact.record.document_id == upload.document_id
            ]
            if existing_records:
                oldest_possible = datetime.min.replace(tzinfo=timezone.utc)
                existing_record = max(
                    existing_records,
                    key=lambda record: record.created_at or oldest_possible,
                )
                return UploadProcessingOutcome(
                    record=existing_record,
                    reused_existing_record=True,
                )

        return UploadProcessingOutcome(
            record=process_uploaded_source(upload, processor=processor),
            reused_existing_record=False,
        )


def _processing_lock(document_id: str) -> threading.Lock:
    with _PROCESSING_LOCKS_GUARD:
        lock = _PROCESSING_LOCKS.get(document_id)
        if lock is None:
            lock = threading.Lock()
            _PROCESSING_LOCKS[document_id] = lock
        return lock


def _find_duplicate(directory: Path, digest: str) -> Path | None:
    for path in directory.iterdir():
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or path.is_symlink():
            continue
        if not path.is_file():
            continue
        try:
            if _file_sha256(path) == digest:
                return path
        except OSError as exc:
            raise UploadStorageError(
                f"Existing source {path.name} could not be checked for duplicates."
            ) from exc
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
