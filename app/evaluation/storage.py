import json
import os
import re
from pathlib import Path

from pydantic import ValidationError

from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class EvaluationStorageError(RuntimeError):
    """Raised when local evaluation records cannot be read or written safely."""


class EvaluationRecordConflictError(FileExistsError):
    """Raised when saving would overwrite an existing evaluation."""


class EvaluationStore:
    def __init__(self, storage_directory: Path | None = None) -> None:
        self.storage_directory = (
            storage_directory or PROJECT_ROOT / "data" / "evaluations"
        ).resolve()

    def records_for_document(self, document_id: str) -> list[EvaluationRecord]:
        directory = self._document_directory(document_id)
        if not directory.exists():
            return []
        if not directory.is_dir():
            raise EvaluationStorageError(
                "The local data/evaluations document path is not a directory."
            )
        records = []
        for path in sorted(directory.glob("*.json")):
            try:
                resolved_path = path.resolve()
                if resolved_path.parent != directory:
                    raise EvaluationStorageError(
                        f"Evaluation record {path.name} resolves outside its document directory."
                    )
                record = EvaluationRecord.model_validate_json(
                    resolved_path.read_text(encoding="utf-8")
                )
                if (
                    record.document_id != document_id
                    or record.evaluation_record_id != path.stem
                    or not _SAFE_ID.fullmatch(record.evaluation_record_id)
                    or record.status != "complete"
                ):
                    raise EvaluationStorageError(
                        f"Evaluation record {path.name} does not match its path or IDs."
                    )
            except EvaluationStorageError:
                raise
            except (OSError, ValidationError, ValueError) as exc:
                raise EvaluationStorageError(
                    f"Evaluation record {path.name} is invalid or unreadable."
                ) from exc
            records.append(record)
        return records

    def save_finalized_record(
        self,
        record: EvaluationRecord,
        extraction: ExtractionRecord,
        ground_truth: GroundTruthRecord,
    ) -> Path:
        validated = EvaluationRecord.model_validate(
            record.model_dump(mode="python")
        )
        if validated.status != "complete":
            raise ValueError("Only complete evaluation records can be saved.")
        if validated.created_at is None:
            raise ValueError("Finalized evaluations require a real UTC timestamp.")
        if ground_truth.annotation_status != "completed":
            raise ValueError("Evaluation requires finalized ground truth.")
        if not (
            validated.document_id == extraction.document_id == ground_truth.document_id
            and validated.extraction_record_id == extraction.extraction_record_id
            and validated.ground_truth_record_id == ground_truth.ground_truth_record_id
        ):
            raise ValueError(
                "Evaluation references must match the supplied source records."
            )
        if not _SAFE_ID.fullmatch(validated.evaluation_record_id):
            raise ValueError(
                "evaluation_record_id contains unsupported path characters"
            )
        self._validate_alignment_references(validated, extraction, ground_truth)

        directory = self._document_directory(validated.document_id)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EvaluationStorageError(
                "The evaluation directory could not be created."
            ) from exc
        output_path = directory / f"{validated.evaluation_record_id}.json"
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
            raise EvaluationRecordConflictError(
                "An evaluation with this ID already exists; nothing was overwritten."
            ) from exc
        except OSError as exc:
            if created:
                output_path.unlink(missing_ok=True)
            raise EvaluationStorageError(
                "The evaluation record could not be saved."
            ) from exc
        return output_path

    @staticmethod
    def _validate_alignment_references(
        record: EvaluationRecord,
        extraction: ExtractionRecord,
        ground_truth: GroundTruthRecord,
    ) -> None:
        extraction_field_ids = {
            field.field_id
            for section in extraction.sections
            for field in section.fields
        }
        eligible_ground_truth_ids = {
            field.ground_truth_field_id
            for field in ground_truth.fields
            if field.value_status == "present"
        }
        aligned_extraction_ids = {
            item.extraction_field_id
            for item in record.field_alignments
            if item.extraction_field_id is not None
        }
        aligned_ground_truth_ids = {
            item.ground_truth_field_id
            for item in record.field_alignments
            if item.ground_truth_field_id is not None
        }
        if aligned_extraction_ids != extraction_field_ids:
            raise ValueError(
                "Evaluation alignments must account for every extraction field."
            )
        if aligned_ground_truth_ids != eligible_ground_truth_ids:
            raise ValueError(
                "Evaluation alignments must account for every present ground-truth field."
            )

    def _document_directory(self, document_id: str) -> Path:
        if not _SAFE_ID.fullmatch(document_id):
            raise ValueError("document_id contains unsupported path characters")
        directory = (self.storage_directory / document_id).resolve()
        if directory.parent != self.storage_directory:
            raise ValueError("document_id resolves outside the evaluations directory")
        return directory
