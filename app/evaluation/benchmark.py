import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from app.annotation.sources import document_id_for_digest
from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord

CANONICAL_UT_REPORTS = (
    "report_001.jpg",
    "report_002.jpg",
    "report_003.jpg",
    "report_004.pdf",
    "report_005.pdf",
    "report_006.pdf",
    "report_007.png",
    "report_009.png",
    "report_010.png",
    "report_011.png",
    "report_012.png",
    "report_013.png",
    "report_014.png",
)
DUPLICATE_UT_REPORTS = {"report_008.png": "report_001.jpg"}


@dataclass(frozen=True)
class BenchmarkDocument:
    filename: str
    document_id: str | None
    extraction_revision_count: int
    finalized_ground_truth_count: int
    evaluation_snapshot_count: int
    status: str


@dataclass(frozen=True)
class AggregateEvaluationMetrics:
    document_sample_size: int
    snapshot_count: int
    evaluated_field_count: int
    exact_string_accuracy: float | None
    field_specific_normalized_accuracy: float | None
    missing_field_rate: float | None
    wrong_field_flag_rate: float | None
    false_positive_flag_rate: float | None
    processing_time_per_page_ms: float | None
    processing_time_document_count: int
    human_review_active_duration_ms: float | None
    human_review_document_count: int


def build_dataset_checklist(
    *,
    raw_directory: Path,
    extractions: list[ExtractionRecord],
    ground_truth_records: list[GroundTruthRecord],
    evaluation_records: list[EvaluationRecord],
) -> list[BenchmarkDocument]:
    result = []
    document_ids = canonical_dataset_document_ids(raw_directory)
    for filename in CANONICAL_UT_REPORTS:
        path = raw_directory / filename
        if not path.is_file():
            result.append(
                BenchmarkDocument(filename, None, 0, 0, 0, "source_missing")
            )
            continue
        document_id = document_ids[filename]
        document_extractions = [
            item for item in extractions if item.document_id == document_id
        ]
        extraction_count = len(document_extractions)
        latest_extraction = max(
            document_extractions,
            key=lambda item: (
                item.created_at or datetime.min.replace(tzinfo=timezone.utc),
                item.extraction_record_id,
            ),
            default=None,
        )
        document_ground_truth = [
            item
            for item in ground_truth_records
            if item.document_id == document_id
            and item.annotation_status == "completed"
            and item.provenance.completed_at is not None
        ]
        ground_truth_count = len(document_ground_truth)
        latest_ground_truth = max(
            document_ground_truth,
            key=lambda item: (item.revision, item.ground_truth_record_id),
            default=None,
        )
        document_evaluations = [
            item
            for item in evaluation_records
            if item.document_id == document_id and item.status == "complete"
        ]
        evaluation_count = len(document_evaluations)
        if latest_extraction is None:
            status = "pending_extraction"
        elif latest_ground_truth is None:
            status = "pending_ground_truth"
        elif not any(
            evaluation.extraction_record_id == latest_extraction.extraction_record_id
            and evaluation.ground_truth_record_id
            == latest_ground_truth.ground_truth_record_id
            for evaluation in document_evaluations
        ):
            status = "pending_evaluation"
        else:
            status = "complete"
        result.append(
            BenchmarkDocument(
                filename=filename,
                document_id=document_id,
                extraction_revision_count=extraction_count,
                finalized_ground_truth_count=ground_truth_count,
                evaluation_snapshot_count=evaluation_count,
                status=status,
            )
        )
    return result


def canonical_dataset_document_ids(raw_directory: Path) -> dict[str, str]:
    document_ids = {}
    for filename in CANONICAL_UT_REPORTS:
        path = raw_directory / filename
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        document_ids[filename] = document_id_for_digest(digest)
    return document_ids


def aggregate_completed_evaluations(
    records: list[EvaluationRecord],
) -> AggregateEvaluationMetrics:
    latest_by_document: dict[str, EvaluationRecord] = {}
    for record in records:
        if record.status != "complete":
            continue
        current = latest_by_document.get(record.document_id)
        if current is None or _evaluation_order_key(record) > _evaluation_order_key(
            current
        ):
            latest_by_document[record.document_id] = record

    latest = list(latest_by_document.values())
    evaluated = [
        record
        for record in latest
        if record.metrics is not None and record.metrics.eligible_field_count > 0
    ]
    alignments = [
        alignment
        for record in evaluated
        for alignment in record.field_alignments
    ]
    ground_truth_alignments = [
        item for item in alignments if item.ground_truth_field_id is not None
    ]
    evaluated_field_count = len(ground_truth_alignments)
    exact_accuracy = _ratio(
        sum(item.exact_string_correctness is True for item in ground_truth_alignments),
        evaluated_field_count,
    )
    normalized_accuracy = _ratio(
        sum(
            item.field_specific_normalized_correctness is True
            for item in ground_truth_alignments
        ),
        evaluated_field_count,
    )
    missed_count = sum(
        item.alignment_status == "missed_extraction"
        for item in ground_truth_alignments
    )
    missing_rate = _ratio(missed_count, evaluated_field_count)
    incorrect_predictions = [
        item
        for item in alignments
        if item.extraction_field_id is not None
        and (
            item.alignment_status == "unmatched_prediction"
            or item.field_specific_normalized_correctness is False
        )
    ]
    wrong_flag_rate = _ratio(
        sum(item.predicted_review_required is True for item in incorrect_predictions),
        len(incorrect_predictions),
    )
    correct_predictions = [
        item
        for item in alignments
        if item.alignment_status == "matched"
        and item.field_specific_normalized_correctness is True
    ]
    if any(item.ground_truth_review_required is None for item in correct_predictions):
        false_positive_rate = None
    else:
        false_positive_rate = _ratio(
            sum(
                item.predicted_review_required is True
                and item.ground_truth_review_required is False
                for item in correct_predictions
            ),
            len(correct_predictions),
        )

    processing_values = [
        record.processing_time_per_page_ms
        for record in latest
        if record.processing_time_per_page_ms is not None
    ]
    review_values = [
        record.human_review_active_duration_ms
        for record in latest
        if record.human_review_active_duration_ms is not None
    ]
    return AggregateEvaluationMetrics(
        document_sample_size=len(evaluated),
        snapshot_count=len(latest),
        evaluated_field_count=evaluated_field_count,
        exact_string_accuracy=exact_accuracy,
        field_specific_normalized_accuracy=normalized_accuracy,
        missing_field_rate=missing_rate,
        wrong_field_flag_rate=wrong_flag_rate,
        false_positive_flag_rate=false_positive_rate,
        processing_time_per_page_ms=(
            mean(processing_values) if processing_values else None
        ),
        processing_time_document_count=len(processing_values),
        human_review_active_duration_ms=(
            mean(review_values) if review_values else None
        ),
        human_review_document_count=len(review_values),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _evaluation_order_key(record: EvaluationRecord) -> tuple[datetime, str]:
    return (
        record.created_at or datetime.min.replace(tzinfo=timezone.utc),
        record.evaluation_record_id,
    )
