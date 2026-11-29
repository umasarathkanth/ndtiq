import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.validation.ground_truth import (
    GroundTruthField,
    GroundTruthRecord,
)
from app.validation.types import PageDimensions, SourceReference

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class RecordConflictError(FileExistsError):
    """Raised when saving would overwrite an existing finalized record."""


class GroundTruthStorageError(RuntimeError):
    """Raised when existing local ground-truth data cannot be read safely."""


class GroundTruthStore:
    def __init__(self, storage_directory: Path | None = None) -> None:
        self.storage_directory = (
            storage_directory or PROJECT_ROOT / "data" / "ground_truth"
        ).resolve()

    @staticmethod
    def new_field_id() -> str:
        return f"gtf_{uuid4().hex}"

    @staticmethod
    def create_field(
        *,
        label_transcription: str | None,
        field_key: str | None,
        ground_truth_value: str | None,
        value_status: str,
        occurrence: int,
        source_ref: SourceReference | None = None,
    ) -> GroundTruthField:
        if not (label_transcription and label_transcription.strip()) and not (
            field_key and field_key.strip()
        ):
            raise ValueError("Provide a label transcription or annotator-defined key.")
        return GroundTruthField(
            ground_truth_field_id=GroundTruthStore.new_field_id(),
            label_transcription=label_transcription,
            field_key=field_key,
            ground_truth_value=ground_truth_value,
            value_status=value_status,
            occurrence=occurrence,
            source_refs=[source_ref] if source_ref is not None else [],
            human_review_required=None,
        )

    def records_for_document(self, document_id: str) -> list[GroundTruthRecord]:
        directory = self._document_directory(document_id)
        if not directory.exists():
            return []
        records = []
        for path in sorted(directory.glob("*.json")):
            try:
                records.append(
                    GroundTruthRecord.model_validate_json(
                        path.read_text(encoding="utf-8")
                    )
                )
            except (OSError, ValueError) as exc:
                raise GroundTruthStorageError(
                    f"Existing ground-truth record {path.name} is invalid or unreadable."
                ) from exc
        return records

    def create_finalized_record(
        self,
        *,
        document_id: str,
        page_dimensions: list[PageDimensions],
        fields: list[GroundTruthField],
    ) -> GroundTruthRecord:
        if not fields:
            raise ValueError("Add at least one field before finalizing.")
        existing_records = self.records_for_document(document_id)
        revisions = [record.revision for record in existing_records]
        if len(revisions) != len(set(revisions)):
            raise GroundTruthStorageError(
                "Existing records have duplicate revisions; resolve the conflict first."
            )
        latest = max(existing_records, key=lambda record: record.revision, default=None)
        now = datetime.now(timezone.utc)
        return GroundTruthRecord(
            schema_version="1.0.0",
            record_type="ground_truth",
            document_id=document_id,
            ground_truth_record_id=f"gt_{uuid4().hex}",
            revision=(latest.revision + 1) if latest else 1,
            supersedes_ground_truth_record_id=(
                latest.ground_truth_record_id if latest else None
            ),
            created_at=now,
            annotation_status="completed",
            page_dimensions=page_dimensions,
            provenance={
                "annotator_id": None,
                "completed_at": now,
            },
            fields=fields,
        )

    def save_finalized_record(self, record: GroundTruthRecord) -> Path:
        if record.annotation_status != "completed":
            raise ValueError("Only finalized ground-truth records can be saved.")
        if record.created_at is None or record.provenance.completed_at is None:
            raise ValueError("Finalized records require real UTC timestamps.")
        if not _SAFE_ID.fullmatch(record.ground_truth_record_id):
            raise ValueError(
                "ground_truth_record_id contains unsupported path characters"
            )

        directory = self._document_directory(record.document_id)
        directory.mkdir(parents=True, exist_ok=True)
        output_path = directory / f"{record.ground_truth_record_id}.json"
        serialized = json.dumps(
            record.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        try:
            with output_path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(serialized)
        except FileExistsError as exc:
            raise RecordConflictError(
                "A finalized record with this ID already exists; nothing was overwritten."
            ) from exc
        return output_path

    def _document_directory(self, document_id: str) -> Path:
        if not _SAFE_ID.fullmatch(document_id):
            raise ValueError("document_id contains unsupported path characters")
        directory = (self.storage_directory / document_id).resolve()
        if directory.parent != self.storage_directory:
            raise ValueError("document_id resolves outside the ground-truth directory")
        return directory
