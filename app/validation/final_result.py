from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, StrictStr, field_validator, model_validator

from app.validation.types import (
    BoundingBox,
    ConfidenceFlag,
    ConfidenceScore,
    ContractModel,
    NonNegativeInt,
    PositiveInt,
    ReviewAction,
)
from app.validation.review import ReviewEvent
from app.validation.ut_fields import FieldValidation

UT_FIELD_KEYS = (
    "inspection_id",
    "inspection_date",
    "component_name",
    "material",
    "ndt_method",
    "inspection_result",
)

FinalReviewStatus = Literal[
    "unreviewed",
    "approved",
    "corrected",
    "rejected",
    "flagged",
    "manually_transcribed",
    "not_extracted",
]


class FinalReviewedCandidate(ContractModel):
    target_field_key: StrictStr | None
    extraction_field_id: StrictStr | None
    label_ocr: StrictStr | None
    raw_value_ocr: StrictStr | None
    original_extracted_value: StrictStr | None
    final_reviewed_value: StrictStr | None
    review_status: FinalReviewStatus
    review_action: ReviewAction | None
    review_event_id: StrictStr | None
    reviewer_id: StrictStr | None
    reviewed_at: datetime | None
    reason: StrictStr | None
    ocr_confidence: ConfidenceScore | None
    extraction_confidence: ConfidenceScore | None
    confidence_flag: ConfidenceFlag | None
    validation: FieldValidation
    page_number: PositiveInt | None
    bounding_box: BoundingBox | None
    source_word_indices: list[NonNegativeInt]
    source_location_note: StrictStr | None = None

    @field_validator("reviewed_at")
    @classmethod
    def reviewed_at_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("reviewed_at must be timezone-aware and in UTC")
        return value

    @model_validator(mode="after")
    def validates_review_state(self) -> "FinalReviewedCandidate":
        if self.review_status == "not_extracted":
            if self.extraction_field_id is not None or self.final_reviewed_value is not None:
                raise ValueError("not_extracted candidates cannot contain an extraction value")
        elif self.review_status == "unreviewed":
            if self.review_action is not None or self.review_event_id is not None:
                raise ValueError("unreviewed candidates cannot reference a review event")
        elif self.review_action is None or self.review_event_id is None:
            raise ValueError("reviewed candidates require a review action and event ID")
        if self.review_status == "rejected" and self.final_reviewed_value is not None:
            raise ValueError("rejected candidates cannot have an effective final value")
        if self.review_status in {"corrected", "manually_transcribed"}:
            if self.final_reviewed_value is None:
                raise ValueError("transcribed candidates require a final value")
        return self


class FinalReviewedTargetField(ContractModel):
    field_key: Literal[
        "inspection_id",
        "inspection_date",
        "component_name",
        "material",
        "ndt_method",
        "inspection_result",
    ]
    candidates: list[FinalReviewedCandidate]

    @model_validator(mode="after")
    def requires_candidate_or_missing_placeholder(self) -> "FinalReviewedTargetField":
        if not self.candidates:
            raise ValueError("each target field requires at least one candidate")
        if len(self.candidates) > 1 and any(
            candidate.review_status == "not_extracted"
            for candidate in self.candidates
        ):
            raise ValueError("missing placeholders cannot coexist with candidates")
        return self


class FinalReviewedRecord(ContractModel):
    schema_version: Literal["1.0.0"]
    record_type: Literal["final_reviewed_result"]
    document_id: Annotated[StrictStr, Field(min_length=1)]
    source_filename: Annotated[StrictStr, Field(min_length=1)]
    extraction_record_id: Annotated[StrictStr, Field(min_length=1)]
    review_record_id: StrictStr | None
    extraction_created_at: datetime | None
    exported_at: datetime
    target_fields: list[FinalReviewedTargetField]
    additional_fields: list[FinalReviewedCandidate]
    review_history: list[ReviewEvent]

    @model_validator(mode="after")
    def validates_complete_target_set(self) -> "FinalReviewedRecord":
        keys = [field.field_key for field in self.target_fields]
        if len(keys) != len(set(keys)) or set(keys) != set(UT_FIELD_KEYS):
            raise ValueError("final result must contain each of the six UT target fields")
        return self
