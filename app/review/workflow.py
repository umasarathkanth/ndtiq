from datetime import datetime, timezone
from uuid import uuid4

from app.review.storage import ReviewStore
from app.validation.extraction import ExtractionRecord
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import ReviewAction


class ReviewWorkflow:
    def __init__(self, store: ReviewStore) -> None:
        self.store = store

    def record_field_action(
        self,
        *,
        extraction: ExtractionRecord,
        field_id: str,
        actor_id: str,
        action: ReviewAction | str,
        reviewer_value: str | None = None,
        reason: str | None = None,
        active_duration_ms: int | None = None,
    ) -> ReviewRecord:
        extraction_field_ids = {
            field.field_id
            for section in extraction.sections
            for field in section.fields
        }
        if field_id not in extraction_field_ids:
            raise ValueError("field_id does not identify a field in this extraction.")
        return self._append_event(
            extraction=extraction,
            field_id=field_id,
            actor_id=actor_id,
            action=action,
            reviewer_value=reviewer_value,
            reason=reason,
            active_duration_ms=active_duration_ms,
        )

    def record_missed_field(
        self,
        *,
        extraction: ExtractionRecord,
        actor_id: str,
        label: str,
        reviewer_value: str,
        source_page_number: int,
        source_location: str | None = None,
        reason: str | None = None,
        active_duration_ms: int | None = None,
    ) -> ReviewRecord:
        normalized_label = label.strip()
        if not normalized_label:
            raise ValueError("A label is required for a missed extraction field.")
        if source_page_number not in {
            page.page_number for page in extraction.page_dimensions
        }:
            raise ValueError("source_page_number is not present in the extraction.")

        details = [
            f"Missed extraction field label: {normalized_label}",
            f"source page: {source_page_number}",
        ]
        if source_location and source_location.strip():
            details.append(f"source location: {source_location.strip()}")
        if reason and reason.strip():
            details.append(f"reviewer note: {reason.strip()}")
        return self._append_event(
            extraction=extraction,
            field_id=f"missed_{uuid4().hex}",
            actor_id=actor_id,
            action=ReviewAction.MANUALLY_TRANSCRIBED,
            reviewer_value=reviewer_value,
            reason="; ".join(details),
            active_duration_ms=active_duration_ms,
        )

    def _append_event(
        self,
        *,
        extraction: ExtractionRecord,
        field_id: str,
        actor_id: str,
        action: ReviewAction | str,
        reviewer_value: str | None,
        reason: str | None,
        active_duration_ms: int | None,
    ) -> ReviewRecord:
        if not actor_id.strip():
            raise ValueError("Enter a reviewer identity before recording an action.")
        try:
            normalized_action = ReviewAction(action)
        except (TypeError, ValueError) as exc:
            raise ValueError("Select a supported review action.") from exc

        normalized_reason = reason.strip() if reason and reason.strip() else None
        if (
            normalized_action in {ReviewAction.REJECTED, ReviewAction.FLAGGED}
            and normalized_reason is None
        ):
            raise ValueError("Rejected and flagged actions require a reason.")
        if (
            normalized_action
            in {ReviewAction.CORRECTED, ReviewAction.MANUALLY_TRANSCRIBED}
            and (reviewer_value is None or not reviewer_value.strip())
        ):
            raise ValueError(
                f"{normalized_action.value} requires a non-empty reviewer value."
            )

        event = ReviewEvent(
            event_id=f"evt_{uuid4().hex}",
            occurred_at=datetime.now(timezone.utc),
            actor_id=actor_id.strip(),
            field_id=field_id,
            action=normalized_action,
            reviewer_value=reviewer_value,
            reason=normalized_reason,
            active_duration_ms=active_duration_ms,
            supersedes_event_id=None,
        )
        return self.store.append_event(
            document_id=extraction.document_id,
            extraction_record_id=extraction.extraction_record_id,
            event=event,
        )
