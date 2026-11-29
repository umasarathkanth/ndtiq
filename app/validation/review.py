from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import Field, StrictStr, field_validator, model_validator

from app.validation.types import (
    ContractRecord,
    ContractModel,
    NonNegativeInt,
    ReviewAction,
)


class ReviewEvent(ContractModel):
    event_id: Annotated[StrictStr, Field(min_length=1)]
    occurred_at: datetime
    actor_id: Annotated[StrictStr, Field(min_length=1)]
    field_id: Annotated[StrictStr, Field(min_length=1)]
    action: ReviewAction
    reviewer_value: StrictStr | None = None
    reason: StrictStr | None = None
    active_duration_ms: NonNegativeInt | None = None
    supersedes_event_id: StrictStr | None = None

    @field_validator("occurred_at")
    @classmethod
    def occurred_at_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("timestamp must be timezone-aware and in UTC")
        return value

    @model_validator(mode="after")
    def value_required_for_transcription(self) -> "ReviewEvent":
        if self.action in {ReviewAction.CORRECTED, ReviewAction.MANUALLY_TRANSCRIBED}:
            if self.reviewer_value is None:
                raise ValueError(f"{self.action.value} requires reviewer_value")
        return self


class ReviewRecord(ContractRecord):
    record_type: Literal["review"]
    review_record_id: Annotated[StrictStr, Field(min_length=1)]
    extraction_record_id: Annotated[StrictStr, Field(min_length=1)]
    events: list[ReviewEvent]

    @model_validator(mode="after")
    def unique_events(self) -> "ReviewRecord":
        ids = [event.event_id for event in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("event_id values must be unique within a review record")
        return self
