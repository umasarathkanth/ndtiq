import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import ValidationError

from app.annotation.storage import GroundTruthStorageError, GroundTruthStore
from app.evaluation.storage import EvaluationStorageError, EvaluationStore
from app.review.extractions import (
    ExtractionRepository,
    ExtractionRepositoryError,
)
from app.review.storage import (
    ReviewStorageError,
    ReviewStore,
    ReviewWriteConflictError,
)
from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord
from app.validation.review import ReviewRecord

ExportRecordType = Literal["extraction", "ground_truth", "review", "evaluation"]
RecordModel = ExtractionRecord | GroundTruthRecord | ReviewRecord | EvaluationRecord

RECORD_TYPE_LABELS: dict[ExportRecordType, str] = {
    "extraction": "Extraction",
    "ground_truth": "Ground truth",
    "review": "Human review",
    "evaluation": "Evaluation",
}

CSV_COLUMNS = (
    "document_id",
    "extraction_record_id",
    "section_name",
    "field_id",
    "label_ocr",
    "normalized_label",
    "raw_value_ocr",
    "extracted_value",
    "ocr_confidence",
    "extraction_confidence",
    "confidence_flag",
    "initial_review_recommendation",
    "page_number",
    "bounding_box_x",
    "bounding_box_y",
    "bounding_box_width",
    "bounding_box_height",
    "source_word_indices_json",
)

_SAFE_FILENAME_CHARS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_SAFE_STORAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


class ExportError(ValueError):
    """Raised when a selected record cannot be safely exported."""


@dataclass(frozen=True)
class ExportArtifact:
    record_type: ExportRecordType
    document_id: str
    record_id: str
    path: Path
    record: RecordModel


@dataclass(frozen=True)
class DownloadFile:
    filename: str
    mime_type: str
    data: bytes


class ExportRepository:
    def __init__(
        self,
        *,
        extraction_repository: ExtractionRepository | None = None,
        ground_truth_store: GroundTruthStore | None = None,
        review_store: ReviewStore | None = None,
        evaluation_store: EvaluationStore | None = None,
    ) -> None:
        self.extraction_repository = extraction_repository or ExtractionRepository()
        self.ground_truth_store = ground_truth_store or GroundTruthStore()
        self.review_store = review_store or ReviewStore()
        self.evaluation_store = evaluation_store or EvaluationStore()

    def list_document_ids(self) -> list[str]:
        try:
            document_ids = {
                artifact.record.document_id
                for artifact in self.extraction_repository.list_records()
            }
        except ExtractionRepositoryError as exc:
            raise ExportError(f"Extraction records could not be listed: {exc}") from exc

        for storage_directory in (
            self.ground_truth_store.storage_directory,
            self.review_store.storage_directory,
            self.evaluation_store.storage_directory,
        ):
            if not storage_directory.exists():
                continue
            if not storage_directory.is_dir():
                raise ExportError(
                    f"Record storage path {storage_directory.name} is not a directory."
                )
            try:
                for path in storage_directory.iterdir():
                    if (
                        path.is_dir()
                        and not path.is_symlink()
                        and any(path.glob("*.json"))
                    ):
                        document_ids.add(path.name)
            except OSError as exc:
                raise ExportError(
                    f"Records in {storage_directory.name} could not be listed."
                ) from exc

        return sorted(document_ids)

    def list_records(
        self,
        document_id: str,
        record_type: ExportRecordType,
    ) -> list[ExportArtifact]:
        if not _SAFE_STORAGE_ID.fullmatch(document_id):
            raise ExportError("The selected document ID is not a safe stored ID.")

        try:
            if record_type == "extraction":
                artifacts = [
                    ExportArtifact(
                        record_type="extraction",
                        document_id=artifact.record.document_id,
                        record_id=artifact.record.extraction_record_id,
                        path=artifact.path,
                        record=artifact.record,
                    )
                    for artifact in self.extraction_repository.list_records()
                    if artifact.record.document_id == document_id
                ]
            elif record_type == "ground_truth":
                artifacts = [
                    self._stored_artifact(
                        record_type,
                        document_id,
                        record.ground_truth_record_id,
                        self.ground_truth_store.storage_directory,
                        record,
                    )
                    for record in self.ground_truth_store.records_for_document(
                        document_id
                    )
                ]
            elif record_type == "review":
                artifacts = [
                    self._stored_artifact(
                        record_type,
                        document_id,
                        record.review_record_id,
                        self.review_store.storage_directory,
                        record,
                    )
                    for record in self.review_store.records_for_document(document_id)
                ]
            elif record_type == "evaluation":
                artifacts = [
                    self._stored_artifact(
                        record_type,
                        document_id,
                        record.evaluation_record_id,
                        self.evaluation_store.storage_directory,
                        record,
                    )
                    for record in self.evaluation_store.records_for_document(
                        document_id
                    )
                ]
            else:
                raise ExportError("The selected record type is not supported.")
        except ExportError:
            raise
        except (
            ExtractionRepositoryError,
            GroundTruthStorageError,
            ReviewStorageError,
            ReviewWriteConflictError,
            EvaluationStorageError,
            OSError,
            ValidationError,
            ValueError,
        ) as exc:
            raise ExportError(
                f"The selected {record_type.replace('_', ' ')} records "
                f"could not be loaded: {exc}"
            ) from exc

        record_ids = [artifact.record_id for artifact in artifacts]
        if len(record_ids) != len(set(record_ids)):
            raise ExportError(
                "Duplicate record IDs exist for this document and record type."
            )
        return sorted(artifacts, key=lambda artifact: artifact.record_id)

    def _stored_artifact(
        self,
        record_type: ExportRecordType,
        document_id: str,
        record_id: str,
        storage_directory: Path,
        record: RecordModel,
    ) -> ExportArtifact:
        if not _SAFE_STORAGE_ID.fullmatch(record_id):
            raise ExportError("The selected record ID is not a safe stored ID.")
        root = storage_directory.resolve()
        document_directory = (root / document_id).resolve()
        if document_directory.parent != root:
            raise ExportError("The selected document resolves outside record storage.")
        path = document_directory / f"{record_id}.json"
        if path.is_symlink() or not path.is_file():
            raise ExportError(
                f"The stored {record_type.replace('_', ' ')} file is missing or unsafe."
            )
        if path.resolve().parent != document_directory:
            raise ExportError("The selected record resolves outside its document folder.")
        return ExportArtifact(
            record_type=record_type,
            document_id=document_id,
            record_id=record_id,
            path=path.resolve(),
            record=record,
        )


def build_json_download(artifact: ExportArtifact) -> DownloadFile:
    payload = _read_validated_payload(artifact)
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ExportError("The selected record cannot be represented as valid JSON.") from exc
    filename = _download_filename(artifact, "json")
    return DownloadFile(
        filename=filename,
        mime_type="application/json",
        data=text.encode("utf-8"),
    )


def build_extraction_csv_download(artifact: ExportArtifact) -> DownloadFile:
    if artifact.record_type != "extraction":
        raise ExportError("CSV export is supported only for extraction records.")

    payload = _read_validated_payload(artifact)
    try:
        record = ExtractionRecord.model_validate(payload)
    except ValidationError as exc:
        raise ExportError("The selected extraction record failed validation.") from exc

    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=CSV_COLUMNS,
        lineterminator="\r\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for section in record.sections:
        for field in section.fields:
            box = field.bounding_box
            writer.writerow(
                {
                    "document_id": record.document_id,
                    "extraction_record_id": record.extraction_record_id,
                    "section_name": section.section_name,
                    "field_id": field.field_id,
                    "label_ocr": field.label_ocr,
                    "normalized_label": field.normalized_label,
                    "raw_value_ocr": field.raw_value_ocr,
                    "extracted_value": field.extracted_value,
                    "ocr_confidence": field.ocr_confidence,
                    "extraction_confidence": field.extraction_confidence,
                    "confidence_flag": field.confidence_flag.value,
                    "initial_review_recommendation": (
                        field.initial_review_recommendation.value
                    ),
                    "page_number": field.page_number,
                    "bounding_box_x": box.x,
                    "bounding_box_y": box.y,
                    "bounding_box_width": box.width,
                    "bounding_box_height": box.height,
                    "source_word_indices_json": json.dumps(
                        field.source_word_indices,
                        separators=(",", ":"),
                    ),
                }
            )

    return DownloadFile(
        filename=_download_filename(artifact, "csv"),
        mime_type="text/csv",
        data=output.getvalue().encode("utf-8-sig"),
    )


def _read_validated_payload(artifact: ExportArtifact) -> dict:
    model_type = {
        "extraction": ExtractionRecord,
        "ground_truth": GroundTruthRecord,
        "review": ReviewRecord,
        "evaluation": EvaluationRecord,
    }[artifact.record_type]
    try:
        raw_text = artifact.path.read_text(encoding="utf-8")
        payload = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
        if not isinstance(payload, dict):
            raise ExportError("The selected record must contain a JSON object.")
        record = model_type.model_validate(payload)
    except ExportError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise ExportError(
            f"The selected {artifact.record_type.replace('_', ' ')} record "
            "is invalid or unreadable."
        ) from exc

    if (
        record.document_id != artifact.document_id
        or _record_id(record, artifact.record_type) != artifact.record_id
    ):
        raise ExportError("The selected record IDs changed after it was listed.")
    return payload


def _record_id(record: RecordModel, record_type: ExportRecordType) -> str:
    if record_type == "extraction" and isinstance(record, ExtractionRecord):
        return record.extraction_record_id
    if record_type == "ground_truth" and isinstance(record, GroundTruthRecord):
        return record.ground_truth_record_id
    if record_type == "review" and isinstance(record, ReviewRecord):
        return record.review_record_id
    if record_type == "evaluation" and isinstance(record, EvaluationRecord):
        return record.evaluation_record_id
    raise ExportError("The selected record does not match its record type.")


def _download_filename(artifact: ExportArtifact, extension: str) -> str:
    document = _filename_component(artifact.document_id)
    record = _filename_component(artifact.record_id)
    return f"ndtiq_{artifact.record_type}_{document}_{record}.{extension}"


def _filename_component(value: str) -> str:
    encoded = quote(value, safe=_SAFE_FILENAME_CHARS).replace(".", "%2E")
    if not encoded or len(encoded) > 384:
        raise ExportError(
            "A record identifier is too long to use safely in a download filename."
        )
    return encoded


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ExportError(f"The stored JSON record contains duplicate key {key!r}.")
        result[key] = value
    return result
