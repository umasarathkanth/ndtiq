import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from pydantic import ValidationError

from app.validation.review import ReviewEvent, ReviewRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class ReviewStorageError(RuntimeError):
    """Raised when local review records cannot be read or written safely."""


class ReviewWriteConflictError(RuntimeError):
    """Raised when a concurrent or conflicting review write is detected."""


class ReviewStore:
    def __init__(self, storage_directory: Path | None = None) -> None:
        self.storage_directory = (
            storage_directory or PROJECT_ROOT / "data" / "reviews"
        ).resolve()

    def records_for_document(self, document_id: str) -> list[ReviewRecord]:
        return [
            record for _, record in self._records_for_document(document_id)
        ]

    def get_for_extraction(
        self,
        document_id: str,
        extraction_record_id: str,
    ) -> ReviewRecord | None:
        records = self._records_for_document(document_id)
        matching = [
            record
            for _, record in records
            if record.extraction_record_id == extraction_record_id
        ]
        if len(matching) > 1:
            raise ReviewWriteConflictError(
                "Multiple review records exist for this extraction; resolve the conflict first."
            )
        return matching[0] if matching else None

    def append_event(
        self,
        *,
        document_id: str,
        extraction_record_id: str,
        event: ReviewEvent,
    ) -> ReviewRecord:
        if not extraction_record_id.strip():
            raise ValueError("extraction_record_id cannot be empty")
        validated_event = ReviewEvent.model_validate(event.model_dump(mode="python"))
        if not validated_event.actor_id.strip():
            raise ValueError("actor_id cannot be empty")
        if not validated_event.field_id.strip():
            raise ValueError("field_id cannot be empty")

        with self._write_lock(document_id) as directory:
            records = self._records_for_document(document_id)
            matching = [
                (path, record)
                for path, record in records
                if record.extraction_record_id == extraction_record_id
            ]
            if len(matching) > 1:
                raise ReviewWriteConflictError(
                    "Multiple review records exist for this extraction; no event was written."
                )

            if matching:
                path, current = matching[0]
                if any(item.event_id == validated_event.event_id for item in current.events):
                    raise ReviewWriteConflictError(
                        "This review event ID already exists; no event was written."
                    )
                updated_data = current.model_dump(mode="python")
                updated_data["events"] = [*current.events, validated_event]
                updated = ReviewRecord.model_validate(updated_data)
                self._replace_record(path, updated)
                return updated

            record = ReviewRecord(
                schema_version="1.0.0",
                record_type="review",
                document_id=document_id,
                review_record_id=f"rv_{uuid4().hex}",
                extraction_record_id=extraction_record_id,
                created_at=datetime.now(timezone.utc),
                events=[validated_event],
            )
            path = directory / f"{record.review_record_id}.json"
            self._create_record(path, record)
            return record

    def _records_for_document(
        self,
        document_id: str,
    ) -> list[tuple[Path, ReviewRecord]]:
        directory = self._document_directory(document_id)
        if not directory.exists():
            return []
        records = []
        for path in sorted(directory.glob("*.json")):
            try:
                resolved_path = path.resolve()
                if resolved_path.parent != directory:
                    raise ReviewStorageError(
                        f"Review record {path.name} resolves outside its document directory."
                    )
                record = ReviewRecord.model_validate_json(
                    resolved_path.read_text(encoding="utf-8")
                )
                if (
                    record.document_id != document_id
                    or record.review_record_id != path.stem
                    or not _SAFE_ID.fullmatch(record.review_record_id)
                ):
                    raise ReviewStorageError(
                        f"Review record {path.name} does not match its path or IDs."
                    )
            except ReviewStorageError:
                raise
            except (OSError, ValidationError, ValueError) as exc:
                raise ReviewStorageError(
                    f"Review record {path.name} is invalid or unreadable."
                ) from exc
            records.append((resolved_path, record))
        return records

    @contextmanager
    def _write_lock(self, document_id: str) -> Iterator[Path]:
        directory = self._document_directory(document_id)
        directory.mkdir(parents=True, exist_ok=True)
        lock_path = directory / ".review.lock"
        with lock_path.open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise ReviewWriteConflictError(
                        "Another review action is being saved; retry shortly."
                    ) from exc
                try:
                    yield directory
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                try:
                    fcntl.flock(
                        lock_file.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                except BlockingIOError as exc:
                    raise ReviewWriteConflictError(
                        "Another review action is being saved; retry shortly."
                    ) from exc
                try:
                    yield directory
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _create_record(self, path: Path, record: ReviewRecord) -> None:
        serialized = self._serialize(record)
        created = False
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                created = True
                output.write(serialized)
                output.flush()
                os.fsync(output.fileno())
        except FileExistsError as exc:
            raise ReviewWriteConflictError(
                "A review record with this ID already exists; nothing was overwritten."
            ) from exc
        except OSError as exc:
            if created:
                path.unlink(missing_ok=True)
            raise ReviewStorageError("The new review record could not be written.") from exc

    def _replace_record(self, path: Path, record: ReviewRecord) -> None:
        temporary_path = path.with_name(f".{path.stem}.{uuid4().hex}.tmp")
        try:
            with temporary_path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(self._serialize(record))
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, path)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise ReviewStorageError(
                "The review event could not be appended; existing history was preserved."
            ) from exc

    @staticmethod
    def _serialize(record: ReviewRecord) -> str:
        return json.dumps(
            record.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        ) + "\n"

    def _document_directory(self, document_id: str) -> Path:
        if not _SAFE_ID.fullmatch(document_id):
            raise ValueError("document_id contains unsupported path characters")
        directory = (self.storage_directory / document_id).resolve()
        if directory.parent != self.storage_directory:
            raise ValueError("document_id resolves outside the reviews directory")
        return directory
