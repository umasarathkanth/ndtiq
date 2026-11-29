from dataclasses import dataclass
from datetime import datetime, timezone
import re
import unicodedata
from typing import Mapping
from uuid import uuid4

from app.validation.evaluation import EvaluationMetrics, EvaluationRecord, FieldAlignment
from app.validation.extraction import ExtractionField, ExtractionRecord
from app.validation.ground_truth import GroundTruthField, GroundTruthRecord
from app.validation.review import ReviewRecord
from app.validation.types import InitialReviewRecommendation
from app.review.storage import ReviewStore


_NORMALIZED_FIELDS = {"component_name", "material", "ndt_method"}


class EvaluationInputError(ValueError):
    """Raised when source records cannot produce a complete evaluation."""


class AlignmentResolutionError(EvaluationInputError):
    """Raised when a ground-truth field has no resolved extraction alignment."""


@dataclass(frozen=True)
class AlignmentProposal:
    ground_truth_field_id: str
    status: str
    suggested_extraction_field_id: str | None
    candidate_extraction_field_ids: tuple[str, ...]
    detail: str


class EvaluationEngine:
    def __init__(self, review_store: ReviewStore | None = None) -> None:
        self.review_store = review_store or ReviewStore()

    def propose_alignments(
        self,
        extraction: ExtractionRecord,
        ground_truth: GroundTruthRecord,
    ) -> list[AlignmentProposal]:
        self._validate_sources(extraction, ground_truth)
        extraction_fields = _extraction_fields(extraction)
        ground_truth_fields = [
            field for field in ground_truth.fields if field.value_status == "present"
        ]
        candidates = {
            field.ground_truth_field_id: tuple(
                item.field_id
                for item in extraction_fields
                if _labels_overlap(field, item)
            )
            for field in ground_truth_fields
        }
        assignments: dict[str, str] = {}
        used_extraction_ids: set[str] = set()

        while True:
            newly_assigned: list[tuple[str, str]] = []
            unresolved = [
                field
                for field in ground_truth_fields
                if field.ground_truth_field_id not in assignments
            ]
            for field in unresolved:
                available = [
                    field_id
                    for field_id in candidates[field.ground_truth_field_id]
                    if field_id not in used_extraction_ids
                ]
                owners = [
                    other
                    for other in unresolved
                    if any(
                        candidate in available
                        for candidate in candidates[other.ground_truth_field_id]
                        if candidate not in used_extraction_ids
                    )
                ]
                if len(available) == 1 and len(owners) == 1:
                    newly_assigned.append(
                        (field.ground_truth_field_id, available[0])
                    )
            if not newly_assigned:
                break
            for ground_truth_id, extraction_id in newly_assigned:
                assignments[ground_truth_id] = extraction_id
                used_extraction_ids.add(extraction_id)

        unresolved_fields = [
            field
            for field in ground_truth_fields
            if field.ground_truth_field_id not in assignments
        ]
        for component_ground_truth, component_extraction in _ambiguous_components(
            unresolved_fields,
            candidates,
            used_extraction_ids,
        ):
            repeated_mapping = _map_repeated_occurrences(
                component_ground_truth,
                component_extraction,
                extraction_fields,
            )
            if repeated_mapping is not None:
                assignments.update(repeated_mapping)
                used_extraction_ids.update(repeated_mapping.values())

        proposals = []
        for field in ground_truth_fields:
            field_id = field.ground_truth_field_id
            candidate_ids = candidates[field_id]
            if field_id in assignments:
                proposals.append(
                    AlignmentProposal(
                        ground_truth_field_id=field_id,
                        status="automatic",
                        suggested_extraction_field_id=assignments[field_id],
                        candidate_extraction_field_ids=candidate_ids,
                        detail="Unique label match or repeated-label occurrence/location match.",
                    )
                )
            elif candidate_ids:
                proposals.append(
                    AlignmentProposal(
                        ground_truth_field_id=field_id,
                        status="ambiguous",
                        suggested_extraction_field_id=None,
                        candidate_extraction_field_ids=candidate_ids,
                        detail="Multiple plausible predictions; choose the correct field manually.",
                    )
                )
            elif _field_label_keys(field):
                proposals.append(
                    AlignmentProposal(
                        ground_truth_field_id=field_id,
                        status="missed",
                        suggested_extraction_field_id=None,
                        candidate_extraction_field_ids=(),
                        detail="No exact normalized label match; mark missed or align manually.",
                    )
                )
            else:
                proposals.append(
                    AlignmentProposal(
                        ground_truth_field_id=field_id,
                        status="needs_manual",
                        suggested_extraction_field_id=None,
                        candidate_extraction_field_ids=(),
                        detail="No ground-truth label or key is available for automatic alignment.",
                    )
                )
        return proposals

    def build_record(
        self,
        extraction: ExtractionRecord,
        ground_truth: GroundTruthRecord,
        manual_alignments: Mapping[str, str | None] | None = None,
    ) -> EvaluationRecord:
        self._validate_sources(extraction, ground_truth)
        extraction_fields = _extraction_fields(extraction)
        extraction_by_id = {field.field_id: field for field in extraction_fields}
        eligible_ground_truth = [
            field for field in ground_truth.fields if field.value_status == "present"
        ]
        proposals = {
            item.ground_truth_field_id: item
            for item in self.propose_alignments(extraction, ground_truth)
        }
        manual = dict(manual_alignments or {})
        valid_ground_truth_ids = {
            field.ground_truth_field_id for field in eligible_ground_truth
        }
        unknown_ids = set(manual) - valid_ground_truth_ids
        if unknown_ids:
            raise EvaluationInputError(
                "Manual alignments contain unknown or non-present ground-truth fields."
            )

        selected: dict[str, str | None] = {}
        used_extraction_ids: set[str] = set()
        for field in eligible_ground_truth:
            field_id = field.ground_truth_field_id
            proposal = proposals[field_id]
            if field_id in manual:
                selected_id = manual[field_id]
            elif proposal.status == "automatic":
                selected_id = proposal.suggested_extraction_field_id
            elif proposal.status == "missed":
                selected_id = None
            else:
                raise AlignmentResolutionError(
                    f"Resolve alignment for ground-truth field {field_id} before finalizing."
                )
            if selected_id is not None:
                if selected_id not in extraction_by_id:
                    raise EvaluationInputError(
                        "Manual alignment references an unknown extraction field."
                    )
                if selected_id in used_extraction_ids:
                    raise EvaluationInputError(
                        "An extraction field cannot align to multiple ground-truth fields."
                    )
                used_extraction_ids.add(selected_id)
            selected[field_id] = selected_id

        ground_truth_by_id = {
            field.ground_truth_field_id: field for field in eligible_ground_truth
        }
        alignments = []
        for field in eligible_ground_truth:
            ground_truth_id = field.ground_truth_field_id
            extraction_id = selected[ground_truth_id]
            if extraction_id is None:
                alignments.append(
                    FieldAlignment(
                        alignment_status="missed_extraction",
                        extraction_field_id=None,
                        ground_truth_field_id=ground_truth_id,
                        exact_string_correctness=False,
                        field_specific_normalized_correctness=False,
                        predicted_review_required=None,
                        ground_truth_review_required=field.human_review_required,
                        flagging_outcome=None,
                    )
                )
                continue

            prediction = extraction_by_id[extraction_id]
            method = _normalization_method(field)
            exact_correct = prediction.extracted_value == field.ground_truth_value
            normalized_correct = _compare_normalized(
                prediction.extracted_value,
                field.ground_truth_value,
                method,
            )
            predicted_review = _prediction_was_flagged(prediction)
            alignments.append(
                FieldAlignment(
                    alignment_status="matched",
                    extraction_field_id=extraction_id,
                    ground_truth_field_id=ground_truth_id,
                    exact_string_correctness=exact_correct,
                    field_specific_normalized_correctness=normalized_correct,
                    predicted_review_required=predicted_review,
                    ground_truth_review_required=field.human_review_required,
                    flagging_outcome=_flagging_outcome(
                        predicted_review,
                        field.human_review_required,
                    ),
                    normalization_method=method,
                )
            )

        for prediction in extraction_fields:
            if prediction.field_id not in used_extraction_ids:
                alignments.append(
                    FieldAlignment(
                        alignment_status="unmatched_prediction",
                        extraction_field_id=prediction.field_id,
                        ground_truth_field_id=None,
                        exact_string_correctness=None,
                        field_specific_normalized_correctness=None,
                        predicted_review_required=_prediction_was_flagged(prediction),
                        ground_truth_review_required=None,
                        flagging_outcome=None,
                    )
                )

        if not alignments:
            raise EvaluationInputError(
                "No eligible ground-truth fields or extraction predictions are available."
            )

        exact_results = [
            item.exact_string_correctness
            for item in alignments
            if item.ground_truth_field_id is not None
        ]
        normalized_results = [
            item.field_specific_normalized_correctness
            for item in alignments
            if item.ground_truth_field_id is not None
        ]
        eligible_count = len(ground_truth_by_id)
        missed_count = sum(
            item.alignment_status == "missed_extraction"
            for item in alignments
        )
        exact_accuracy = (
            sum(bool(value) for value in exact_results) / eligible_count
            if eligible_count
            else None
        )
        normalized_accuracy = (
            sum(bool(value) for value in normalized_results) / eligible_count
            if eligible_count
            else None
        )

        incorrect_predictions = [
            item
            for item in alignments
            if item.extraction_field_id is not None
            and (
                item.alignment_status == "unmatched_prediction"
                or item.field_specific_normalized_correctness is False
            )
        ]
        correct_predictions = [
            item
            for item in alignments
            if item.alignment_status == "matched"
            and item.field_specific_normalized_correctness is True
        ]
        reasons: dict[str, str] = {}
        if eligible_count == 0:
            reasons["exact_string_accuracy"] = (
                "No present ground-truth fields are eligible for value comparison."
            )
            reasons["field_specific_normalized_accuracy"] = (
                "No present ground-truth fields are eligible for value comparison."
            )
            reasons["missing_field_rate"] = (
                "No present ground-truth fields are eligible for a missing-field denominator."
            )
            missing_field_rate = None
        else:
            missing_field_rate = missed_count / eligible_count
        if incorrect_predictions:
            wrong_flag_rate = sum(
                bool(item.predicted_review_required)
                for item in incorrect_predictions
            ) / len(incorrect_predictions)
        else:
            wrong_flag_rate = None
            reasons["wrong_field_flag_rate"] = (
                "No incorrect extraction predictions; the denominator is zero."
            )

        if not correct_predictions:
            false_positive_flag_rate = None
            reasons["false_positive_flag_rate"] = (
                "No correct extracted fields; the denominator is zero."
            )
        elif any(
            item.ground_truth_review_required is None
            for item in correct_predictions
        ):
            false_positive_flag_rate = None
            reasons["false_positive_flag_rate"] = (
                "Ground-truth review requirements are missing for at least one correct field."
            )
        else:
            false_positive_flag_rate = sum(
                item.predicted_review_required is True
                and item.ground_truth_review_required is False
                for item in correct_predictions
            ) / len(correct_predictions)

        duration = _total_processing_duration(extraction)
        if duration is None:
            processing_per_page = None
            reasons["processing_time_per_page_ms"] = (
                "Total processing time and a complete set of stage durations are unavailable."
            )
        else:
            processing_per_page = duration / extraction.document_metadata.page_count

        review_record = self.review_store.get_for_extraction(
            extraction.document_id,
            extraction.extraction_record_id,
        )
        human_duration, review_reason = _human_review_duration(review_record)
        if human_duration is None:
            reasons["human_review_active_duration_ms"] = review_reason

        metrics = EvaluationMetrics(
            eligible_field_count=eligible_count,
            exact_string_accuracy=exact_accuracy,
            field_specific_normalized_accuracy=normalized_accuracy,
            missing_field_rate=missing_field_rate,
            missed_ground_truth_fields=missed_count,
            unmatched_predictions=sum(
                item.alignment_status == "unmatched_prediction"
                for item in alignments
            ),
            wrong_field_flag_rate=wrong_flag_rate,
            false_positive_flag_rate=false_positive_flag_rate,
        )
        return EvaluationRecord(
            schema_version="1.2.0",
            record_type="evaluation",
            document_id=extraction.document_id,
            evaluation_record_id=f"ev_{uuid4().hex}",
            extraction_record_id=extraction.extraction_record_id,
            ground_truth_record_id=ground_truth.ground_truth_record_id,
            created_at=datetime.now(timezone.utc),
            status="complete",
            field_alignments=alignments,
            table_statuses=[
                {
                    "section_name": table.section_name,
                    "extraction_status": table.extraction_status,
                    "included_in_field_metrics": False,
                }
                for table in extraction.tables
            ],
            total_processing_duration_ms=duration,
            processing_time_per_page_ms=processing_per_page,
            human_review_active_duration_ms=human_duration,
            metrics=metrics,
            metric_unavailability_reasons=reasons,
        )

    @staticmethod
    def _validate_sources(
        extraction: ExtractionRecord,
        ground_truth: GroundTruthRecord,
    ) -> None:
        if extraction.document_id != ground_truth.document_id:
            raise EvaluationInputError(
                "Extraction and ground-truth records must belong to the same document."
            )
        if ground_truth.annotation_status != "completed":
            raise EvaluationInputError(
                "Evaluation requires finalized ground truth."
            )


def _extraction_fields(record: ExtractionRecord) -> list[ExtractionField]:
    return [
        field
        for section in record.sections
        for field in section.fields
    ]


def _field_label_keys(field: GroundTruthField) -> set[str]:
    return {
        key
        for key in (_canonical_key(field.field_key), _canonical_key(field.label_transcription))
        if key
    }


def _labels_overlap(ground_truth: GroundTruthField, extraction: ExtractionField) -> bool:
    ground_truth_keys = _field_label_keys(ground_truth)
    extraction_keys = {
        key
        for key in (
            _canonical_key(extraction.normalized_label),
            _canonical_key(extraction.label_ocr),
        )
        if key
    }
    return bool(ground_truth_keys & extraction_keys)


def _canonical_key(value: str | None) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", "_", normalized)


def _field_location_key(
    *,
    page_number: int,
    x: int,
    y: int,
    field_id: str,
) -> tuple[int, int, int, str]:
    return page_number, y, x, field_id


def _ground_truth_location(
    field: GroundTruthField,
) -> tuple[int, int, int, str] | None:
    for source in field.source_refs:
        if source.bounding_box is not None:
            return _field_location_key(
                page_number=source.page_number,
                x=source.bounding_box.x,
                y=source.bounding_box.y,
                field_id=field.ground_truth_field_id,
            )
    return None


def _extraction_location(field: ExtractionField) -> tuple[int, int, int, str]:
    return _field_location_key(
        page_number=field.page_number,
        x=field.bounding_box.x,
        y=field.bounding_box.y,
        field_id=field.field_id,
    )


def _ambiguous_components(
    ground_truth_fields: list[GroundTruthField],
    candidates: dict[str, tuple[str, ...]],
    used_extraction_ids: set[str],
) -> list[tuple[list[GroundTruthField], list[str]]]:
    ground_truth_by_id = {
        field.ground_truth_field_id: field for field in ground_truth_fields
    }
    remaining = set(ground_truth_by_id)
    components = []
    while remaining:
        root = remaining.pop()
        component_ground_truth_ids = {root}
        component_extraction_ids: set[str] = set()
        pending_ground_truth = [root]
        while pending_ground_truth:
            ground_truth_id = pending_ground_truth.pop()
            adjacent_extraction_ids = {
                item
                for item in candidates[ground_truth_id]
                if item not in used_extraction_ids
            }
            new_extraction_ids = adjacent_extraction_ids - component_extraction_ids
            component_extraction_ids.update(new_extraction_ids)
            for other_id in list(remaining):
                if adjacent_extraction_ids.intersection(candidates[other_id]):
                    remaining.remove(other_id)
                    component_ground_truth_ids.add(other_id)
                    pending_ground_truth.append(other_id)
        if component_extraction_ids:
            components.append(
                (
                    [ground_truth_by_id[item] for item in component_ground_truth_ids],
                    sorted(component_extraction_ids),
                )
            )
    return components


def _map_repeated_occurrences(
    ground_truth_fields: list[GroundTruthField],
    extraction_ids: list[str],
    extraction_fields: list[ExtractionField],
) -> dict[str, str] | None:
    if len(ground_truth_fields) < 2 or len(ground_truth_fields) != len(extraction_ids):
        return None
    count = len(ground_truth_fields)
    occurrences = [field.occurrence for field in ground_truth_fields]
    if sorted(occurrences) != list(range(1, count + 1)):
        return None
    gt_location_by_id: dict[str, tuple[int, int, int, str]] = {}
    for field in ground_truth_fields:
        location = _ground_truth_location(field)
        if location is None:
            return None
        gt_location_by_id[field.ground_truth_field_id] = location
    if len({location[:3] for location in gt_location_by_id.values()}) != count:
        return None
    gt_in_document_order = sorted(
        ground_truth_fields,
        key=lambda field: gt_location_by_id[field.ground_truth_field_id],
    )
    if [field.occurrence for field in gt_in_document_order] != list(
        range(1, count + 1)
    ):
        return None
    extraction_by_id = {field.field_id: field for field in extraction_fields}
    prediction_locations = [
        _extraction_location(extraction_by_id[field_id]) for field_id in extraction_ids
    ]
    if len({location[:3] for location in prediction_locations}) != count:
        return None
    predictions_in_document_order = sorted(
        extraction_ids,
        key=lambda field_id: _extraction_location(extraction_by_id[field_id]),
    )
    ground_truth_by_occurrence = sorted(
        ground_truth_fields,
        key=lambda field: field.occurrence,
    )
    return {
        ground_truth_field.ground_truth_field_id: extraction_id
        for ground_truth_field, extraction_id in zip(
            ground_truth_by_occurrence,
            predictions_in_document_order,
        )
    }


def _normalization_method(field: GroundTruthField) -> str:
    key = _canonical_key(field.field_key or field.label_transcription)
    return "casefold_whitespace" if key in _NORMALIZED_FIELDS else "identity_exact"


def _normalize_value(value: str, method: str) -> str:
    if method == "casefold_whitespace":
        normalized = unicodedata.normalize("NFKC", value)
        return " ".join(normalized.split()).casefold()
    return value


def _compare_normalized(
    predicted: str | None,
    expected: str,
    method: str,
) -> bool:
    return predicted is not None and _normalize_value(
        predicted, method
    ) == _normalize_value(expected, method)


def _prediction_was_flagged(field: ExtractionField) -> bool:
    return (
        field.initial_review_recommendation
        != InitialReviewRecommendation.PENDING_REVIEW
    )


def _flagging_outcome(
    predicted_review_required: bool,
    ground_truth_review_required: bool | None,
) -> str | None:
    if ground_truth_review_required is None:
        return None
    return {
        (True, True): "true_positive",
        (True, False): "false_positive",
        (False, True): "false_negative",
        (False, False): "true_negative",
    }[(predicted_review_required, ground_truth_review_required)]


def _total_processing_duration(record: ExtractionRecord) -> int | None:
    if record.processing.total_processing_duration_ms is not None:
        return record.processing.total_processing_duration_ms
    stage_durations = (
        record.processing.preprocessing_duration_ms,
        record.processing.ocr_duration_ms,
        record.processing.extraction_duration_ms,
        record.processing.validation_duration_ms,
    )
    if all(duration is not None for duration in stage_durations):
        return sum(duration for duration in stage_durations if duration is not None)
    return None


def _human_review_duration(
    review_record: ReviewRecord | None,
) -> tuple[int | None, str]:
    if review_record is None:
        return None, "No review record exists for this extraction."
    if not review_record.events:
        return 0, ""
    durations = [event.active_duration_ms for event in review_record.events]
    if any(duration is None for duration in durations):
        return None, "One or more review events have no measured active duration."
    return sum(duration for duration in durations if duration is not None), ""
