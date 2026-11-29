import re
from datetime import datetime, timezone

from app.validation.extraction import ExtractionField, ExtractionRecord
from app.validation.final_result import (
    FinalReviewedCandidate,
    FinalReviewedRecord,
    FinalReviewedTargetField,
    UT_FIELD_KEYS,
)
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import ReviewAction
from app.validation.ut_fields import FieldValidation, validate_ut_value

_FIELD_LABELS = {
    "inspection_id": {
        "inspection id",
        "inspection number",
        "inspection no",
        "report id",
        "report number",
        "report no",
    },
    "inspection_date": {
        "inspection date",
        "date of inspection",
        "examination date",
        "date of examination",
    },
    "component_name": {"component", "component name", "part name", "test object"},
    "material": {"material", "material grade"},
    "ndt_method": {
        "ndt method",
        "test method",
        "testing method",
        "method",
    },
    "inspection_result": {
        "inspection result",
        "examination result",
        "test result",
        "result",
        "conclusion",
    },
}


class FinalResultError(ValueError):
    """Raised when extraction and review history cannot form a safe final result."""


def build_final_reviewed_record(
    extraction: ExtractionRecord,
    review_record: ReviewRecord | None,
) -> FinalReviewedRecord:
    if review_record is not None and (
        review_record.document_id != extraction.document_id
        or review_record.extraction_record_id != extraction.extraction_record_id
    ):
        raise FinalResultError(
            "The review history does not belong to the selected extraction revision."
        )

    fields = [
        field
        for section in extraction.sections
        for field in section.fields
    ]
    fields_by_id = {field.field_id: field for field in fields}
    latest_events: dict[str, ReviewEvent] = {}
    if review_record is not None:
        for event in review_record.events:
            if event.field_id not in fields_by_id and not event.field_id.startswith("missed_"):
                raise FinalResultError(
                    "Review history contains an event for an unknown extraction field."
                )
            latest_events[event.field_id] = event

    candidates_by_key: dict[str, list[FinalReviewedCandidate]] = {
        key: [] for key in UT_FIELD_KEYS
    }
    additional_fields: list[FinalReviewedCandidate] = []
    for field in fields:
        key = field.normalized_label if field.normalized_label in candidates_by_key else None
        candidate = _candidate_from_extraction(
            field,
            key,
            latest_events.get(field.field_id),
        )
        if key is None:
            additional_fields.append(candidate)
        else:
            candidates_by_key[key].append(candidate)

    for event in latest_events.values():
        if not event.field_id.startswith("missed_"):
            continue
        label, page_number, source_location = _missed_field_details(event)
        key = _target_key_for_label(label)
        candidate = _candidate_from_missed_event(
            event,
            key,
            label,
            page_number,
            source_location,
        )
        if key is None:
            additional_fields.append(candidate)
        else:
            candidates_by_key[key].append(candidate)

    target_fields = []
    for key in UT_FIELD_KEYS:
        candidates = candidates_by_key[key]
        if not candidates:
            candidates = [_not_extracted_candidate(key)]
        target_fields.append(
            FinalReviewedTargetField(field_key=key, candidates=candidates)
        )

    return FinalReviewedRecord(
        schema_version="1.0.0",
        record_type="final_reviewed_result",
        document_id=extraction.document_id,
        source_filename=extraction.document_metadata.source_filename,
        extraction_record_id=extraction.extraction_record_id,
        review_record_id=(
            review_record.review_record_id if review_record is not None else None
        ),
        extraction_created_at=extraction.created_at,
        exported_at=datetime.now(timezone.utc),
        target_fields=target_fields,
        additional_fields=additional_fields,
        review_history=(
            [event.model_copy(deep=True) for event in review_record.events]
            if review_record is not None
            else []
        ),
    )


def _candidate_from_extraction(
    field: ExtractionField,
    key: str | None,
    event: ReviewEvent | None,
) -> FinalReviewedCandidate:
    status, action, final_value = _effective_review_state(field.extracted_value, event)
    validation = _validation_for_value(key, final_value)
    return FinalReviewedCandidate(
        target_field_key=key,
        extraction_field_id=field.field_id,
        label_ocr=field.label_ocr,
        raw_value_ocr=field.raw_value_ocr,
        original_extracted_value=field.extracted_value,
        final_reviewed_value=final_value,
        review_status=status,
        review_action=action,
        review_event_id=event.event_id if event is not None else None,
        reviewer_id=event.actor_id if event is not None else None,
        reviewed_at=event.occurred_at if event is not None else None,
        reason=event.reason if event is not None else None,
        ocr_confidence=field.ocr_confidence,
        extraction_confidence=field.extraction_confidence,
        confidence_flag=field.confidence_flag,
        validation=validation,
        page_number=field.page_number,
        bounding_box=field.bounding_box,
        source_word_indices=list(field.source_word_indices),
    )


def _candidate_from_missed_event(
    event: ReviewEvent,
    key: str | None,
    label: str,
    page_number: int | None,
    source_location: str | None,
) -> FinalReviewedCandidate:
    status, action, final_value = _effective_review_state(None, event)
    return FinalReviewedCandidate(
        target_field_key=key,
        extraction_field_id=event.field_id,
        label_ocr=label,
        raw_value_ocr=None,
        original_extracted_value=None,
        final_reviewed_value=final_value,
        review_status=status,
        review_action=action,
        review_event_id=event.event_id,
        reviewer_id=event.actor_id,
        reviewed_at=event.occurred_at,
        reason=event.reason,
        ocr_confidence=None,
        extraction_confidence=None,
        confidence_flag=None,
        validation=_validation_for_value(key, final_value),
        page_number=page_number,
        bounding_box=None,
        source_word_indices=[],
        source_location_note=source_location,
    )


def _not_extracted_candidate(key: str) -> FinalReviewedCandidate:
    return FinalReviewedCandidate(
        target_field_key=key,
        extraction_field_id=None,
        label_ocr=None,
        raw_value_ocr=None,
        original_extracted_value=None,
        final_reviewed_value=None,
        review_status="not_extracted",
        review_action=None,
        review_event_id=None,
        reviewer_id=None,
        reviewed_at=None,
        reason="No extraction candidate was found for this target field.",
        ocr_confidence=None,
        extraction_confidence=None,
        confidence_flag=None,
        validation=validate_ut_value(key, None),
        page_number=None,
        bounding_box=None,
        source_word_indices=[],
    )


def _effective_review_state(
    original_value: str | None,
    event: ReviewEvent | None,
) -> tuple[str, ReviewAction | None, str | None]:
    if event is None:
        return "unreviewed", None, original_value
    if event.action == ReviewAction.APPROVED:
        return "approved", event.action, original_value
    if event.action == ReviewAction.CORRECTED:
        if event.reviewer_value is None or not event.reviewer_value.strip():
            raise FinalResultError(
                "A corrected review event has no usable reviewer value."
            )
        return "corrected", event.action, event.reviewer_value
    if event.action == ReviewAction.MANUALLY_TRANSCRIBED:
        if event.reviewer_value is None or not event.reviewer_value.strip():
            raise FinalResultError(
                "A manual transcription event has no usable reviewer value."
            )
        return "manually_transcribed", event.action, event.reviewer_value
    if event.action == ReviewAction.REJECTED:
        return "rejected", event.action, None
    if event.action == ReviewAction.FLAGGED:
        return "flagged", event.action, original_value
    raise FinalResultError("The review history contains an unsupported action.")


def _validation_for_value(
    key: str | None,
    value: str | None,
) -> FieldValidation:
    if key is None:
        return FieldValidation(
            status="warning",
            messages=["This additional field is outside the six UT target fields."],
        )
    return validate_ut_value(key, value)


def _missed_field_details(
    event: ReviewEvent,
) -> tuple[str, int | None, str | None]:
    reason = event.reason or ""
    label_match = re.search(
        r"Missed extraction field label:\s*(.*?)(?:;\s*source page:|$)",
        reason,
    )
    page_match = re.search(r"\bsource page:\s*(\d+)", reason)
    location_match = re.search(r"\bsource location:\s*(.*?)(?:;\s|$)", reason)
    return (
        label_match.group(1).strip() if label_match else "Missed extraction field",
        int(page_match.group(1)) if page_match else None,
        location_match.group(1).strip() if location_match else None,
    )


def _target_key_for_label(label: str) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
    return next(
        (key for key, aliases in _FIELD_LABELS.items() if normalized in aliases),
        None,
    )
