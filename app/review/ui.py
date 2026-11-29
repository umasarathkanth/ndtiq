import time

import streamlit as st
from pydantic import ValidationError

from app.annotation.sources import LoadedSource, RawSourceRepository, SourceDocumentError
from app.review.extractions import ExtractionArtifact, ExtractionRepository, ExtractionRepositoryError
from app.review.storage import (
    ReviewStorageError,
    ReviewStore,
    ReviewWriteConflictError,
)
from app.review.workflow import ReviewWorkflow
from app.validation.extraction import ExtractionField, ExtractionRecord
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import ReviewAction

PREVIEW_BASE_WIDTH_PX = 440
PANE_HEIGHT_PX = 700
VALUE_ACTIONS = {
    ReviewAction.CORRECTED.value,
    ReviewAction.MANUALLY_TRANSCRIBED.value,
}


def render_review_app() -> None:
    st.set_page_config(page_title="NDTiQ Human Review", layout="wide")
    st.title("NDTiQ — Extraction review")
    st.caption(
        "Review immutable extraction predictions against the original source. "
        "Ground-truth annotations are not loaded."
    )

    extraction_repository = ExtractionRepository()
    source_repository = RawSourceRepository()
    store = ReviewStore()
    workflow = ReviewWorkflow(store)
    try:
        artifacts = extraction_repository.list_records()
    except ExtractionRepositoryError as exc:
        st.error(str(exc))
        return
    if not artifacts:
        st.warning("No valid extraction records were found in data/extracted/.")
        return

    artifacts_by_key = {artifact.key: artifact for artifact in artifacts}
    selected_key = st.selectbox(
        "Extraction record",
        options=list(artifacts_by_key),
        format_func=lambda key: artifacts_by_key[key].display_label,
    )
    artifact = artifacts_by_key[selected_key]
    extraction = artifact.record
    _pause_previous_timer(selected_key)
    reviewer_id = st.text_input(
        "Reviewer identity",
        key="review_reviewer_id",
        help="Enter the reviewer identity to store with each action.",
    )
    timer = _get_timer_state(selected_key)
    timer_controls = st.columns([1, 1, 3])
    with timer_controls[0]:
        if st.button(
            "Start / resume timer",
            disabled=timer["started_at"] is not None,
            key="review_timer_start",
        ):
            timer["started_at"] = time.monotonic()
            timer["measured"] = True
            st.rerun()
    with timer_controls[1]:
        if st.button(
            "Pause timer",
            disabled=timer["started_at"] is None,
            key="review_timer_pause",
        ):
            _pause_timer(timer)
            st.rerun()
    with timer_controls[2]:
        if timer["measured"]:
            st.caption(
                f"Measured active time since last action: "
                f"{_timer_elapsed_ms(timer) / 1000:.1f} seconds"
            )
        else:
            st.caption("Start the timer to measure active review time.")

    try:
        review_record = store.get_for_extraction(
            extraction.document_id,
            extraction.extraction_record_id,
        )
        source = source_repository.load(
            extraction.document_metadata.source_filename
        )
        if source.document_id != extraction.document_id:
            raise SourceDocumentError(
                "The source document version does not match this extraction."
            )
    except (
        ReviewStorageError,
        ReviewWriteConflictError,
        SourceDocumentError,
        ValueError,
    ) as exc:
        st.error(str(exc))
        return

    notice = st.session_state.pop("review_action_notice", None)
    if notice:
        st.success(notice)
    if not reviewer_id.strip():
        st.info("Enter a reviewer identity before recording an action.")
    if not timer["measured"]:
        st.info("Start the active review timer before recording an action.")

    source_column, review_column = st.columns([1, 1.4], gap="medium")
    with source_column:
        with st.container(height=PANE_HEIGHT_PX, border=True):
            st.subheader("Original source")
            page_number = st.selectbox(
                "Inspect page",
                options=[page.page_number for page in source.pages],
                format_func=lambda value: f"Page {value} of {len(source.pages)}",
                key=f"review_page_{selected_key}",
            )
            page = source.pages[page_number - 1]
            st.caption(f"Current page: {page.page_number} of {len(source.pages)}")
            zoom_percent = st.slider(
                "Preview zoom",
                min_value=50,
                max_value=150,
                value=100,
                step=25,
                format="%d%%",
                key=f"review_zoom_{selected_key}",
            )
            width = round(
                min(page.width_px, PREVIEW_BASE_WIDTH_PX) * zoom_percent / 100
            )
            st.image(
                page.image_bytes,
                caption=f"{source.filename} — page {page.page_number}",
                width=max(1, width),
            )

    with review_column:
        with st.container(height=PANE_HEIGHT_PX, border=True):
            st.subheader("Extracted fields")
            if review_record is None:
                st.caption("No review actions have been recorded for this extraction.")
                events = []
            else:
                events = review_record.events
                st.caption(f"Recorded human actions: {len(events)}")
            fields = [
                field
                for section in extraction.sections
                for field in section.fields
            ]
            field_ids = {field.field_id for field in fields}
            events_by_field = _events_by_field(events, field_ids)

            for section in extraction.sections:
                if len(extraction.sections) > 1:
                    st.markdown(f"**{section.section_name}**")
                for field in section.fields:
                    _render_extraction_field(
                        extraction=extraction,
                        field=field,
                        prior_events=events_by_field.get(field.field_id, []),
                        reviewer_id=reviewer_id,
                        timer=timer,
                        workflow=workflow,
                    )

            missed_events = [
                event for event in events if event.field_id not in field_ids
            ]
            if missed_events:
                with st.expander(
                    f"Previously transcribed missed fields ({len(missed_events)})"
                ):
                    for event in missed_events:
                        _render_event(event)

            _render_missed_field_form(
                extraction=extraction,
                reviewer_id=reviewer_id,
                timer=timer,
                workflow=workflow,
            )


def _render_extraction_field(
    *,
    extraction: ExtractionRecord,
    field: ExtractionField,
    prior_events: list[ReviewEvent],
    reviewer_id: str,
    timer: dict,
    workflow: ReviewWorkflow,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{field.label_ocr or '(unlabelled field)'}**")
        st.write(
            "Extracted value:",
            field.extracted_value if field.extracted_value is not None else "(none)",
        )
        st.caption(
            f"OCR confidence: {_confidence_text(field.ocr_confidence)} · "
            f"Flag: {field.confidence_flag.value} · Page: {field.page_number} · "
            f"Source box: x={field.bounding_box.x}, y={field.bounding_box.y}, "
            f"width={field.bounding_box.width}, height={field.bounding_box.height}"
        )

        if prior_events:
            with st.expander(f"Review history ({len(prior_events)})"):
                for event in prior_events:
                    _render_event(event)

        action_key = _field_widget_key(extraction, field, "action")
        action = st.selectbox(
            "Review action",
            options=[item.value for item in ReviewAction],
            format_func=lambda value: value.replace("_", " ").title(),
            key=action_key,
        )
        value = None
        if action in VALUE_ACTIONS:
            value = st.text_area(
                "Reviewer value",
                key=_field_widget_key(extraction, field, "value"),
            )
        reason = st.text_area(
            "Reason (required for rejected or flagged actions)",
            key=_field_widget_key(extraction, field, "reason"),
        )
        if st.button(
            "Record action",
            disabled=not reviewer_id.strip() or not timer["measured"],
            key=_field_widget_key(extraction, field, "submit"),
        ):
            try:
                record = workflow.record_field_action(
                    extraction=extraction,
                    field_id=field.field_id,
                    actor_id=reviewer_id,
                    action=action,
                    reviewer_value=value,
                    reason=reason,
                    active_duration_ms=_timer_elapsed_ms(timer),
                )
            except (ValidationError, ValueError) as exc:
                st.error(str(exc))
                return
            except (ReviewStorageError, ReviewWriteConflictError, OSError) as exc:
                st.error(str(exc))
                return
            _consume_timer(timer)
            st.session_state["review_action_notice"] = (
                f"Action recorded. Review history now contains {len(record.events)} event(s)."
            )
            st.rerun()


def _render_missed_field_form(
    *,
    extraction: ExtractionRecord,
    reviewer_id: str,
    timer: dict,
    workflow: ReviewWorkflow,
) -> None:
    with st.expander("Manually transcribe a field missed by extraction"):
        label = st.text_input(
            "Missed field label",
            key=f"review_missed_{extraction.extraction_record_id}_label",
        )
        value = st.text_area(
            "Missed field value",
            key=f"review_missed_{extraction.extraction_record_id}_value",
        )
        page_number = st.selectbox(
            "Missed field source page",
            options=[page.page_number for page in extraction.page_dimensions],
            key=f"review_missed_{extraction.extraction_record_id}_page",
        )
        source_location = st.text_input(
            "Missed field source location",
            key=f"review_missed_{extraction.extraction_record_id}_location",
        )
        reason = st.text_area(
            "Additional reason or note",
            key=f"review_missed_{extraction.extraction_record_id}_reason",
        )
        if st.button(
            "Record missed field transcription",
            disabled=not reviewer_id.strip() or not timer["measured"],
            key=f"review_missed_{extraction.extraction_record_id}_submit",
        ):
            try:
                record = workflow.record_missed_field(
                    extraction=extraction,
                    actor_id=reviewer_id,
                    label=label,
                    reviewer_value=value,
                    source_page_number=page_number,
                    source_location=source_location,
                    reason=reason,
                    active_duration_ms=_timer_elapsed_ms(timer),
                )
            except (ValidationError, ValueError) as exc:
                st.error(str(exc))
                return
            except (ReviewStorageError, ReviewWriteConflictError, OSError) as exc:
                st.error(str(exc))
                return
            _consume_timer(timer)
            st.session_state["review_action_notice"] = (
                f"Missed field recorded. Review history now contains {len(record.events)} event(s)."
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


def _render_event(event: ReviewEvent) -> None:
    value = (
        f" · reviewer value: {event.reviewer_value}"
        if event.reviewer_value is not None
        else ""
    )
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
    return "unavailable" if value is None else f"{value:g}"


def _field_widget_key(
    extraction: ExtractionRecord,
    field: ExtractionField,
    name: str,
) -> str:
    return (
        f"review_{extraction.extraction_record_id}_"
        f"{field.field_id}_{name}"
    )


def _timer_state_key(extraction_key: str) -> str:
    return f"review_timer_{extraction_key}"


def _get_timer_state(extraction_key: str) -> dict:
    return st.session_state.setdefault(
        _timer_state_key(extraction_key),
        {"elapsed_ms": 0, "started_at": None, "measured": False},
    )


def _pause_previous_timer(selected_key: str) -> None:
    previous_key = st.session_state.get("review_selected_extraction_key")
    if previous_key and previous_key != selected_key:
        _pause_timer(_get_timer_state(previous_key))
    st.session_state["review_selected_extraction_key"] = selected_key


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
