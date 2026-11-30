import hashlib
import time

import streamlit as st
from pydantic import ValidationError

from app.annotation.sources import LoadedSource, SourceDocumentError, load_source_bytes
from app.exports import (
    ExportError,
    build_final_reviewed_csv_download,
    build_final_reviewed_json_download,
)
from app.pipeline.service import DocumentProcessingError
from app.pipeline.storage import ExtractionStorageError
from app.review.storage import (
    ReviewStorageError,
    ReviewStore,
    ReviewWriteConflictError,
)
from app.review.workflow import ReviewWorkflow
from app.source_viewer import render_source_viewer
from app.uploads import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    StoredUpload,
    UploadStorageError,
    UploadValidationError,
    process_or_reuse_uploaded_source,
    process_uploaded_source,
    save_uploaded_source,
)
from app.validation.extraction import ExtractionField, ExtractionRecord
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import InitialReviewRecommendation, ReviewAction
from app.validation.ut_fields import validate_ut_value

VALUE_ACTIONS = {
    ReviewAction.CORRECTED.value,
    ReviewAction.MANUALLY_TRANSCRIBED.value,
}
REASON_ACTIONS = {ReviewAction.REJECTED.value, ReviewAction.FLAGGED.value}


def render_processing_page() -> None:
    st.header("Document extraction and review")
    st.caption(
        "Upload a PDF, JPG, or PNG, inspect the original, process locally, then "
        "review and export the result. OCR is sent only to the configured local Docker service."
    )
    uploaded_file = st.file_uploader(
        "1. Upload an inspection report",
        type=["pdf", "jpg", "jpeg", "png"],
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        help=f"Maximum upload size: {MAX_UPLOAD_SIZE_MB} MiB.",
        key="ndtiq_document_upload",
    )

    source: LoadedSource | None = None
    content = b""
    if uploaded_file is not None:
        content = uploaded_file.getvalue()
        identity = hashlib.sha256(
            uploaded_file.name.encode("utf-8") + b"\0" + content
        ).hexdigest()
        previous_identity = st.session_state.get("ndtiq_active_upload_identity")
        if previous_identity != identity:
            st.session_state["ndtiq_active_upload_identity"] = identity
            st.session_state.pop("ndtiq_upload_result", None)
        if len(content) > MAX_UPLOAD_SIZE_BYTES:
            st.error(f"The upload exceeds the {MAX_UPLOAD_SIZE_MB} MiB size limit.")
        else:
            try:
                source = load_source_bytes(uploaded_file.name, content)
            except SourceDocumentError as exc:
                st.error(f"This file cannot be previewed safely: {exc}")
            else:
                st.subheader("2. Preview the original report")
                _render_source_preview(source, key_prefix="ndtiq_upload_preview")
                st.caption(
                    f"Validated content · {len(source.pages)} page(s) · "
                    f"Document ID `{source.document_id}`"
                )

    submitted = st.button(
        "3. Process document",
        type="primary",
        disabled=uploaded_file is None or source is None,
        key="ndtiq_upload_process",
    )
    if submitted and uploaded_file is not None and source is not None:
        st.session_state.pop("ndtiq_upload_result", None)
        stored: StoredUpload | None = None
        try:
            stored = save_uploaded_source(uploaded_file.name, content)
            with st.spinner("Processing every page with local OCR..."):
                outcome = process_or_reuse_uploaded_source(stored)
        except (
            SourceDocumentError,
            UploadValidationError,
            UploadStorageError,
            DocumentProcessingError,
            ExtractionStorageError,
            OSError,
            ValueError,
        ) as exc:
            if stored is not None:
                st.info(
                    f"The validated source is saved locally as `{stored.path.name}`. "
                    "Processing did not complete; you can safely retry."
                )
            st.error(f"Could not process this upload: {exc}")
        else:
            st.session_state["ndtiq_upload_result"] = {
                "record": outcome.record,
                "stored": stored,
                "reused_existing_record": outcome.reused_existing_record,
            }

    result = st.session_state.get("ndtiq_upload_result")
    if result is not None:
        _render_extraction_result(
            result["record"],
            result["stored"],
            reused_existing_record=result["reused_existing_record"],
            reprocessed=result.get("reprocessed", False),
        )


def _render_source_preview(source: LoadedSource, *, key_prefix: str) -> None:
    page_number = st.selectbox(
        "Preview page",
        options=[page.page_number for page in source.pages],
        format_func=lambda value: f"Page {value} of {len(source.pages)}",
        key=f"{key_prefix}_{source.document_id}_page",
    )
    page = source.pages[page_number - 1]
    st.caption(f"{source.filename} — page {page.page_number}")
    render_source_viewer(
        page,
        alt_text=f"{source.filename}, page {page.page_number}",
    )


def _render_extraction_result(
    record: ExtractionRecord,
    stored: StoredUpload,
    *,
    reused_existing_record: bool,
    reprocessed: bool,
) -> None:
    st.divider()
    st.subheader("4. Inspect extracted fields")
    if reused_existing_record:
        st.info(
            "This source already has an extraction. The existing immutable revision "
            "is shown; another extraction was not created."
        )
        if st.button(
            "Run a new extraction revision",
            key=f"ndtiq_reprocess_{record.extraction_record_id}",
        ):
            try:
                with st.spinner("Processing document with the local OCR service..."):
                    new_record = process_uploaded_source(stored)
            except (
                UploadValidationError,
                UploadStorageError,
                DocumentProcessingError,
                ExtractionStorageError,
                OSError,
                ValueError,
            ) as exc:
                st.error(f"Could not process this source: {exc}")
            else:
                st.session_state["ndtiq_upload_result"] = {
                    "record": new_record,
                    "stored": stored,
                    "reused_existing_record": False,
                    "reprocessed": True,
                }
                st.rerun()
    elif reprocessed:
        st.success(f"A new extraction revision was created for `{stored.path.name}`.")
    elif stored.duplicate_content:
        st.info(f"Reused the existing source `{stored.path.name}`.")
    else:
        st.success(f"Source saved locally as `{stored.path.name}`.")

    duration = record.processing.total_processing_duration_ms
    metric_columns = st.columns(3)
    metric_columns[0].metric("Pages", record.document_metadata.page_count)
    metric_columns[1].metric(
        "Automated processing",
        "Unavailable" if duration is None else f"{duration} ms",
    )
    metric_columns[2].metric(
        "Field candidates",
        sum(len(section.fields) for section in record.sections),
    )
    st.caption(
        f"Document ID: `{record.document_id}` · "
        f"Extraction revision: `{record.extraction_record_id}`"
    )
    st.caption(
        "OCR confidence is recognition confidence, not extraction accuracy. "
        f"Fields below {record.confidence_policy.threshold}/100 are flagged for review."
    )
    _render_review_and_export(record, stored)


def _render_review_and_export(record: ExtractionRecord, stored: StoredUpload) -> None:
    review_store = ReviewStore()
    workflow = ReviewWorkflow(review_store)
    try:
        review_record = review_store.get_for_extraction(
            record.document_id,
            record.extraction_record_id,
        )
    except (ReviewStorageError, ReviewWriteConflictError, ValueError) as exc:
        st.error(f"Review history could not be loaded: {exc}")
        return
    notice = st.session_state.pop("ndtiq_review_notice", None)
    if notice:
        st.success(notice)

    try:
        source_bytes = stored.path.read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != stored.sha256:
            st.error("The stored source no longer matches the processed document.")
            return
        source = load_source_bytes(stored.path.name, source_bytes)
        if source.document_id != record.document_id:
            st.error("The source document identity does not match this extraction.")
            return
    except (OSError, SourceDocumentError, ValueError) as exc:
        st.error(f"The original source is unavailable for review: {exc}")
        return

    reviewer_id = st.text_input(
        "Reviewer identity",
        key=f"ndtiq_reviewer_{record.extraction_record_id}",
        help="This self-reported identity is stored with each review event.",
    )
    timer = _get_timer_state(record.extraction_record_id)
    timer_columns = st.columns([1, 1, 3])
    with timer_columns[0]:
        if st.button(
            "Start / resume review timer",
            disabled=timer["started_at"] is not None,
            key=f"ndtiq_timer_start_{record.extraction_record_id}",
        ):
            timer["started_at"] = time.monotonic()
            timer["measured"] = True
            st.rerun()
    with timer_columns[1]:
        if st.button(
            "Pause review timer",
            disabled=timer["started_at"] is None,
            key=f"ndtiq_timer_pause_{record.extraction_record_id}",
        ):
            _pause_timer(timer)
            st.rerun()
    with timer_columns[2]:
        if timer["measured"]:
            st.caption(
                f"Measured active review time: {_timer_elapsed_ms(timer) / 1000:.1f} seconds"
            )
        else:
            st.caption("Start the timer to record human review time.")

    if not reviewer_id.strip():
        st.info("Enter a reviewer identity before recording an action.")
    if not timer["measured"]:
        st.info("Start the timer before recording a review action.")

    source_column, fields_column = st.columns([1, 1.35], gap="medium")
    with source_column:
        with st.container(border=True):
            st.subheader("Original report")
            _render_source_preview(source, key_prefix="ndtiq_review_source")

    fields = [
        field
        for section in record.sections
        for field in section.fields
    ]
    field_ids = {field.field_id for field in fields}
    events = review_record.events if review_record is not None else []
    events_by_field = _events_by_field(events, field_ids)
    with fields_column:
        with st.container(border=True):
            st.subheader("Extracted fields and human actions")
            if not fields:
                st.warning(
                    "No labeled field candidates were detected. Review the report "
                    "and use the missed-field transcription form below."
                )
            for field in fields:
                _render_review_field(
                    record=record,
                    field=field,
                    prior_events=events_by_field.get(field.field_id, []),
                    reviewer_id=reviewer_id,
                    timer=timer,
                    workflow=workflow,
                )
            missed_events = [event for event in events if event.field_id not in field_ids]
            if missed_events:
                with st.expander(f"Manually transcribed fields ({len(missed_events)})"):
                    for event in missed_events:
                        _render_review_event(event)
            _render_missed_field_form(
                record=record,
                reviewer_id=reviewer_id,
                timer=timer,
                workflow=workflow,
            )

    latest_count = sum(
        bool(_latest_event(events_by_field.get(field.field_id, [])))
        for field in fields
    )
    st.subheader("5. Download final reviewed result")
    st.caption(
        "JSON and CSV preserve original OCR/candidate values separately from the "
        "effective reviewed value. Unreviewed values remain explicitly marked "
        "unreviewed; they are not treated as human-approved."
    )
    if latest_count < len(fields):
        st.info(
            f"{len(fields) - latest_count} extracted field(s) have no human action yet. "
            "They can still be exported and will be labeled unreviewed."
        )
    try:
        json_download = build_final_reviewed_json_download(record, review_record)
        csv_download = build_final_reviewed_csv_download(record, review_record)
    except ExportError as exc:
        st.error(f"Final reviewed export is unavailable: {exc}")
        return
    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "Download final result (JSON)",
            data=json_download.data,
            file_name=json_download.filename,
            mime=json_download.mime_type,
            key=f"ndtiq_final_json_{record.extraction_record_id}",
        )
    with download_columns[1]:
        st.download_button(
            "Download final result (CSV)",
            data=csv_download.data,
            file_name=csv_download.filename,
            mime=csv_download.mime_type,
            key=f"ndtiq_final_csv_{record.extraction_record_id}",
        )
    st.caption(
        f"Review history: {len(events)} event(s) · "
        f"Review record: {review_record.review_record_id if review_record else 'not created'}"
    )


def _render_review_field(
    *,
    record: ExtractionRecord,
    field: ExtractionField,
    prior_events: list[ReviewEvent],
    reviewer_id: str,
    timer: dict,
    workflow: ReviewWorkflow,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{field.label_ocr or '(unlabelled field)'}**")
        st.write(
            "Original OCR value:",
            field.raw_value_ocr if field.raw_value_ocr is not None else "(none)",
        )
        st.write(
            "Original extracted candidate:",
            field.extracted_value
            if field.extracted_value is not None
            else "(no value associated)",
        )
        latest = _latest_event(prior_events)
        current_value = _current_reviewed_value(field, latest)
        st.write(
            "Current reviewed value:",
            current_value if current_value is not None else "(no accepted value)",
        )
        validation = field.field_validation or validate_ut_value(
            field.normalized_label or "",
            field.extracted_value,
        )
        validation_text = (
            "; ".join(validation.messages)
            if validation.messages
            else "No validation warning."
        )
        st.caption(
            f"OCR confidence: {_confidence_text(field.ocr_confidence)} · "
            f"confidence flag: {field.confidence_flag.value} · "
            f"initial recommendation: "
            f"{field.initial_review_recommendation.value.replace('_', ' ')} · "
            f"validation: {validation.status} — {validation_text}"
        )
        if (
            field.confidence_flag.value != "normal"
            or field.initial_review_recommendation
            != InitialReviewRecommendation.PENDING_REVIEW
            or validation.status in {"warning", "ambiguous", "missing"}
        ):
            st.warning(
                field.review_note or "Verify this field against the original report."
            )
        else:
            st.info("This candidate remains unverified until a reviewer acts.")

        if prior_events:
            with st.expander(f"Review history ({len(prior_events)})"):
                for event in prior_events:
                    _render_review_event(event)

        action_key = _review_key(record, field, "action")
        action_options = [action.value for action in ReviewAction]
        initial_action = (
            latest.action.value
            if latest is not None
            else ReviewAction.APPROVED.value
        )
        initial_index = action_options.index(initial_action)
        action = st.selectbox(
            "Review action",
            options=action_options,
            index=initial_index,
            format_func=lambda value: value.replace("_", " ").title(),
            key=action_key,
        )
        value_key = _review_key(record, field, "value")
        reason_key = _review_key(record, field, "reason")
        if value_key not in st.session_state:
            st.session_state[value_key] = (
                latest.reviewer_value if latest and latest.reviewer_value else ""
            )
        if reason_key not in st.session_state:
            st.session_state[reason_key] = (
                latest.reason if latest and latest.reason else ""
            )
        reviewer_value = None
        if action in VALUE_ACTIONS:
            reviewer_value = st.text_area(
                "Reviewer value",
                placeholder="Enter the value verified in the original report.",
                key=value_key,
            )
        reason = st.text_area(
            "Reason (required for rejected or flagged actions)",
            key=reason_key,
        )
        normalized_reason = reason.strip() or None
        value_for_action = (
            reviewer_value if action in VALUE_ACTIONS else None
        )
        duplicate = (
            latest is not None
            and latest.actor_id == reviewer_id.strip()
            and latest.action.value == action
            and latest.reviewer_value == value_for_action
            and latest.reason == normalized_reason
        )
        if duplicate:
            st.caption("This exact action is already the latest event; no duplicate will be added.")
        submit_disabled = (
            not reviewer_id.strip()
            or not timer["measured"]
            or duplicate
            or (action in VALUE_ACTIONS and not (reviewer_value or "").strip())
            or (action in REASON_ACTIONS and normalized_reason is None)
        )
        if st.button(
            "Record human action",
            disabled=submit_disabled,
            key=_review_key(record, field, "submit"),
        ):
            try:
                saved = workflow.record_field_action(
                    extraction=record,
                    field_id=field.field_id,
                    actor_id=reviewer_id,
                    action=action,
                    reviewer_value=value_for_action,
                    reason=normalized_reason,
                    active_duration_ms=_timer_elapsed_ms(timer),
                )
            except (ValidationError, ValueError) as exc:
                st.error(f"Review action was not recorded: {exc}")
                return
            except (ReviewStorageError, ReviewWriteConflictError, OSError) as exc:
                st.error(f"Review action was not recorded: {exc}")
                return
            _consume_timer(timer)
            st.session_state["ndtiq_review_notice"] = (
                f"Review action saved. History now has {len(saved.events)} event(s)."
            )
            st.rerun()


def _render_missed_field_form(
    *,
    record: ExtractionRecord,
    reviewer_id: str,
    timer: dict,
    workflow: ReviewWorkflow,
) -> None:
    with st.expander("Transcribe a report field extraction missed"):
        label = st.text_input(
            "Field label",
            key=f"ndtiq_missed_{record.extraction_record_id}_label",
        )
        value = st.text_area(
            "Verified value",
            key=f"ndtiq_missed_{record.extraction_record_id}_value",
        )
        page_number = st.selectbox(
            "Source page",
            options=[page.page_number for page in record.page_dimensions],
            key=f"ndtiq_missed_{record.extraction_record_id}_page",
        )
        source_location = st.text_input(
            "Source location (optional)",
            placeholder="e.g., results table, second row",
            key=f"ndtiq_missed_{record.extraction_record_id}_location",
        )
        reason = st.text_area(
            "Reviewer note (optional)",
            key=f"ndtiq_missed_{record.extraction_record_id}_reason",
        )
        if st.button(
            "Save missed-field transcription",
            disabled=(
                not reviewer_id.strip()
                or not timer["measured"]
                or not label.strip()
                or not value.strip()
            ),
            key=f"ndtiq_missed_{record.extraction_record_id}_submit",
        ):
            try:
                saved = workflow.record_missed_field(
                    extraction=record,
                    actor_id=reviewer_id,
                    label=label,
                    reviewer_value=value,
                    source_page_number=page_number,
                    source_location=source_location,
                    reason=reason,
                    active_duration_ms=_timer_elapsed_ms(timer),
                )
            except (ValidationError, ValueError) as exc:
                st.error(f"Missed field was not recorded: {exc}")
                return
            except (ReviewStorageError, ReviewWriteConflictError, OSError) as exc:
                st.error(f"Missed field was not recorded: {exc}")
                return
            _consume_timer(timer)
            st.session_state["ndtiq_review_notice"] = (
                f"Missed field saved. History now has {len(saved.events)} event(s)."
            )
            st.rerun()


def _events_by_field(
    events: list[ReviewEvent],
    extraction_field_ids: set[str],
) -> dict[str, list[ReviewEvent]]:
    grouped: dict[str, list[ReviewEvent]] = {}
    for event in events:
        if event.field_id in extraction_field_ids:
            grouped.setdefault(event.field_id, []).append(event)
    return grouped


def _latest_event(events: list[ReviewEvent]) -> ReviewEvent | None:
    return events[-1] if events else None


def _current_reviewed_value(
    field: ExtractionField,
    event: ReviewEvent | None,
) -> str | None:
    if event is None:
        return field.extracted_value
    if event.action in {
        ReviewAction.CORRECTED,
        ReviewAction.MANUALLY_TRANSCRIBED,
    }:
        return event.reviewer_value
    if event.action == ReviewAction.REJECTED:
        return None
    return field.extracted_value


def _render_review_event(event: ReviewEvent) -> None:
    value = f" · reviewer value: {event.reviewer_value}" if event.reviewer_value else ""
    reason = f" · reason: {event.reason}" if event.reason else ""
    duration = (
        f" · active: {event.active_duration_ms} ms"
        if event.active_duration_ms is not None
        else " · active duration unmeasured"
    )
    st.caption(
        f"{event.occurred_at.isoformat()} · {event.actor_id} · "
        f"{event.action.value}{value}{reason}{duration}"
    )


def _confidence_text(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:g}/100"


def _review_key(
    record: ExtractionRecord,
    field: ExtractionField,
    suffix: str,
) -> str:
    return (
        f"ndtiq_review_{record.extraction_record_id}_"
        f"{field.field_id}_{suffix}"
    )


def _get_timer_state(extraction_record_id: str) -> dict:
    return st.session_state.setdefault(
        f"ndtiq_review_timer_{extraction_record_id}",
        {"elapsed_ms": 0, "started_at": None, "measured": False},
    )


def _timer_elapsed_ms(timer: dict) -> int | None:
    if not timer["measured"]:
        return None
    elapsed_ms = timer["elapsed_ms"]
    if timer["started_at"] is not None:
        elapsed_ms += max(0, int((time.monotonic() - timer["started_at"]) * 1000))
    return elapsed_ms


def _pause_timer(timer: dict) -> None:
    if timer["started_at"] is not None:
        timer["elapsed_ms"] = _timer_elapsed_ms(timer)
        timer["started_at"] = None


def _consume_timer(timer: dict) -> None:
    if timer["measured"]:
        timer["elapsed_ms"] = 0
        if timer["started_at"] is not None:
            timer["started_at"] = time.monotonic()
