from datetime import datetime, timedelta
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, StrictStr
from pydantic import field_validator


NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(gt=0)]
ConfidenceScore = Annotated[FiniteFloat, Field(ge=0, le=100)]
NonNegativeFloat = Annotated[FiniteFloat, Field(ge=0)]
SchemaVersion = Literal["1.0.0"]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ConfidenceFlag(str, Enum):
    NORMAL = "normal"
    LOW = "low"
    UNAVAILABLE = "unavailable"


class ReviewStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    AMBIGUOUS = "ambiguous"
    MANUAL_TRANSCRIPTION_REQUIRED = "manual_transcription_required"


class InitialReviewRecommendation(str, Enum):
    PENDING_REVIEW = "pending_review"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    AMBIGUOUS = "ambiguous"
    MANUAL_TRANSCRIPTION_REQUIRED = "manual_transcription_required"


class ReviewAction(str, Enum):
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    FLAGGED = "flagged"
    MANUALLY_TRANSCRIBED = "manually_transcribed"


class ContractRecord(ContractModel):
    schema_version: SchemaVersion
    document_id: Annotated[StrictStr, Field(min_length=1)]
    created_at: datetime | None

    @field_validator("created_at")
    @classmethod
    def created_at_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            _require_utc(value)
        return value


def _require_utc(value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("timestamp must be timezone-aware and in UTC")


class BoundingBox(ContractModel):
    x: NonNegativeInt
    y: NonNegativeInt
    width: PositiveInt
    height: PositiveInt


class PageDimensions(ContractModel):
    page_number: PositiveInt
    width_px: PositiveInt
    height_px: PositiveInt


class SourceReference(ContractModel):
    page_number: PositiveInt
    bounding_box: BoundingBox | None = None
    note: StrictStr | None = None
