import json
import os
import re
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from app.validation.extraction import ExtractionRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class ExtractionStorageError(RuntimeError):
    """Raised when an extraction record cannot be safely persisted."""


class ExtractionRecordConflictError(FileExistsError):
    """Raised when an extraction record ID already exists."""


class ExtractionStore:
    def __init__(self, storage_directory: Path | None = None) -> None:
        self.storage_directory = (
            storage_directory or PROJECT_ROOT / "data" / "extracted"
        ).resolve()

    @staticmethod
    def new_record_id() -> str:
        return f"ext_{uuid4().hex}"

    def save_record(self, record: ExtractionRecord) -> Path:
        try:
            validated = ExtractionRecord.model_validate(
                record.model_dump(mode="python")
            )
        except (AttributeError, ValidationError, TypeError, ValueError):
            raise ExtractionStorageError(
                "The extraction record failed contract validation."
            ) from None

        if validated.created_at is None:
            raise ValueError("Persisted extraction records require a real timestamp.")
        if not _SAFE_ID.fullmatch(validated.document_id):
            raise ValueError("document_id contains unsupported path characters")
        if not _SAFE_ID.fullmatch(validated.extraction_record_id):
            raise ValueError(
                "extraction_record_id contains unsupported path characters"
            )

        directory = self._document_directory(validated.document_id)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ExtractionStorageError(
                "The extraction document directory could not be created."
            ) from exc

        output_path = directory / f"{validated.extraction_record_id}.json"
        serialized = json.dumps(
            validated.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        created = False
        try:
            with output_path.open("x", encoding="utf-8", newline="\n") as output:
                created = True
                output.write(serialized)
                output.flush()
                os.fsync(output.fileno())
        except FileExistsError as exc:
            raise ExtractionRecordConflictError(
                "An extraction record with this ID already exists; nothing was overwritten."
            ) from exc
        except OSError as exc:
            if created:
                try:
                    output_path.unlink()
                except OSError as cleanup_error:
                    raise ExtractionStorageError(
                        "Saving failed and its incomplete file could not be removed; "
                        f"inspect {output_path.name} before retrying."
                    ) from cleanup_error
            raise ExtractionStorageError(
                "The extraction record could not be saved."
            ) from exc
        return output_path

    def _document_directory(self, document_id: str) -> Path:
        if not _SAFE_ID.fullmatch(document_id):
            raise ValueError("document_id contains unsupported path characters")
        directory = (self.storage_directory / document_id).resolve()
        if directory.parent != self.storage_directory:
            raise ValueError("document_id resolves outside the extraction directory")
        return directory
