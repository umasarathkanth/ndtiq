from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictStr, field_validator, model_validator

from app.validation.types import (
    ContractRecord,
    ContractModel,
    PageDimensions,
    PositiveInt,
    SourceReference,
)


class GroundTruthField(ContractModel):
    ground_truth_field_id: Annotated[StrictStr, Field(min_length=1)]
    label_transcription: StrictStr | None
    field_key: StrictStr | None
    ground_truth_value: StrictStr | None
    value_status: Literal[
        "pending_annotation", "present", "illegible", "not_present", "not_applicable"
    ]
    occurrence: PositiveInt
    source_refs: list[SourceReference]
    human_review_required: StrictBool | None = None

    @model_validator(mode="after")
    def validates_value_status(self) -> "GroundTruthField":
        if self.value_status == "present" and self.ground_truth_value is None:
            raise ValueError("present ground-truth fields require a value")
        if self.value_status in {"illegible", "not_present", "not_applicable"}:
            if self.ground_truth_value is not None:
                raise ValueError("non-present ground-truth fields must have a null value")
        return self


class AnnotationProvenance(ContractModel):
    annotator_id: StrictStr | None
    completed_at: datetime | None

    @field_validator("completed_at")
    @classmethod
    def completed_at_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() != timedelta(0)
        ):
            raise ValueError("timestamp must be timezone-aware and in UTC")
        return value


class GroundTruthRecord(ContractRecord):
    record_type: Literal["ground_truth"]
    ground_truth_record_id: Annotated[StrictStr, Field(min_length=1)]
    revision: PositiveInt
    supersedes_ground_truth_record_id: StrictStr | None
    annotation_status: Literal[
        "not_started", "in_progress", "completed", "adjudication_required"
    ]
    page_dimensions: list[PageDimensions]
    provenance: AnnotationProvenance
    fields: list[GroundTruthField]

    @model_validator(mode="after")
    def validates_unique_fields_and_sources(self) -> "GroundTruthRecord":
        ids = [field.ground_truth_field_id for field in self.fields]
        if len(ids) != len(set(ids)):
            raise ValueError("ground_truth_field_id values must be unique")
        dimensions = {page.page_number: page for page in self.page_dimensions}
        if len(dimensions) != len(self.page_dimensions):
            raise ValueError("page_dimensions contains duplicate page numbers")
        for field in self.fields:
            for source in field.source_refs:
                page = dimensions.get(source.page_number)
                if page is None:
                    raise ValueError("ground-truth source references an unknown page")
                box = source.bounding_box
                if box is not None and (
                    box.x + box.width > page.width_px
                    or box.y + box.height > page.height_px
                ):
                    raise ValueError("ground-truth bounding box exceeds page dimensions")
        if self.annotation_status == "completed":
            if self.provenance.completed_at is None:
                raise ValueError("completed annotations require completed_at")
            if any(field.value_status == "pending_annotation" for field in self.fields):
                raise ValueError("completed annotations cannot contain pending fields")
        return self
