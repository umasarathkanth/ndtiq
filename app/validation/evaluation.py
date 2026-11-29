from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    FiniteFloat,
    StrictBool,
    StrictStr,
    field_validator,
    model_validator,
)

from app.validation.types import (
    ContractRecord,
    ContractModel,
    NonNegativeFloat,
    NonNegativeInt,
)

EvaluationSchemaVersion = Literal["1.0.0", "1.1.0", "1.2.0"]


class FieldAlignment(ContractModel):
    alignment_status: Literal[
        "matched", "missed_extraction", "unmatched_prediction"
    ]
    extraction_field_id: Annotated[StrictStr, Field(min_length=1)] | None
    ground_truth_field_id: Annotated[StrictStr, Field(min_length=1)] | None
    exact_string_correctness: StrictBool | None = None
    field_specific_normalized_correctness: StrictBool | None = None
    predicted_review_required: StrictBool | None = None
    ground_truth_review_required: StrictBool | None = None
    flagging_outcome: Literal[
        "true_positive", "false_positive", "false_negative", "true_negative"
    ] | None = None
    normalization_method: Literal["identity_exact", "casefold_whitespace"] | None = None

    @model_validator(mode="after")
    def ids_match_alignment_status(self) -> "FieldAlignment":
        if self.alignment_status == "matched":
            valid = self.extraction_field_id is not None and self.ground_truth_field_id is not None
        elif self.alignment_status == "missed_extraction":
            valid = self.extraction_field_id is None and self.ground_truth_field_id is not None
        else:
            valid = self.extraction_field_id is not None and self.ground_truth_field_id is None
        if not valid:
            raise ValueError("field IDs do not match alignment_status")

        if self.predicted_review_required is None or self.ground_truth_review_required is None:
            if self.flagging_outcome is not None:
                raise ValueError("flagging_outcome requires both review flags")
        else:
            expected = {
                (True, True): "true_positive",
                (True, False): "false_positive",
                (False, True): "false_negative",
                (False, False): "true_negative",
            }[(self.predicted_review_required, self.ground_truth_review_required)]
            if self.flagging_outcome != expected:
                raise ValueError("flagging_outcome conflicts with the review flags")
        if (
            self.normalization_method is not None
            and self.alignment_status != "matched"
        ):
            raise ValueError("normalization_method is only valid for matched fields")
        return self


class TableEvaluationStatus(ContractModel):
    section_name: Annotated[StrictStr, Field(min_length=1)]
    extraction_status: Literal[
        "not_reconstructed", "partially_reconstructed", "reconstructed"
    ]
    included_in_field_metrics: StrictBool


class EvaluationMetrics(ContractModel):
    eligible_field_count: NonNegativeInt
    exact_string_accuracy: FiniteFloat | None = Field(default=None, ge=0, le=1)
    field_specific_normalized_accuracy: FiniteFloat | None = Field(
        default=None, ge=0, le=1
    )
    missing_field_rate: FiniteFloat | None = Field(default=None, ge=0, le=1)
    missed_ground_truth_fields: NonNegativeInt
    unmatched_predictions: NonNegativeInt
    wrong_field_flag_rate: FiniteFloat | None = Field(default=None, ge=0, le=1)
    false_positive_flag_rate: FiniteFloat | None = Field(default=None, ge=0, le=1)

    @field_validator(
        "exact_string_accuracy",
        "field_specific_normalized_accuracy",
        "missing_field_rate",
        "wrong_field_flag_rate",
        "false_positive_flag_rate",
        mode="before",
    )
    @classmethod
    def reject_boolean_rates(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("evaluation rates must be finite numbers or null")
        return value


class EvaluationRecord(ContractRecord):
    schema_version: EvaluationSchemaVersion
    record_type: Literal["evaluation"]
    evaluation_record_id: Annotated[StrictStr, Field(min_length=1)]
    extraction_record_id: Annotated[StrictStr, Field(min_length=1)]
    ground_truth_record_id: StrictStr | None
    status: Literal["awaiting_ground_truth", "awaiting_alignment", "complete"]
    field_alignments: list[FieldAlignment]
    table_statuses: list[TableEvaluationStatus]
    total_processing_duration_ms: NonNegativeInt | None = None
    processing_time_per_page_ms: NonNegativeFloat | None = None
    human_review_active_duration_ms: NonNegativeInt | None = None
    metrics: EvaluationMetrics | None = None
    metric_unavailability_reasons: dict[StrictStr, StrictStr] = Field(
        default_factory=dict
    )

    @field_validator("metric_unavailability_reasons")
    @classmethod
    def validates_metric_reasons(
        cls,
        value: dict[str, str],
    ) -> dict[str, str]:
        supported_metrics = {
            "exact_string_accuracy",
            "field_specific_normalized_accuracy",
            "missing_field_rate",
            "wrong_field_flag_rate",
            "false_positive_flag_rate",
            "processing_time_per_page_ms",
            "human_review_active_duration_ms",
        }
        if set(value) - supported_metrics:
            raise ValueError("metric unavailability reason names an unsupported metric")
        if any(not name.strip() or not reason.strip() for name, reason in value.items()):
            raise ValueError("metric unavailability reasons must be non-empty")
        return value

    @field_validator("processing_time_per_page_ms", mode="before")
    @classmethod
    def reject_boolean_processing_time(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("processing time must be a finite number or null")
        return value

    @model_validator(mode="after")
    def validates_snapshot_completion(self) -> "EvaluationRecord":
        extraction_ids = [
            item.extraction_field_id
            for item in self.field_alignments
            if item.extraction_field_id is not None
        ]
        ground_truth_ids = [
            item.ground_truth_field_id
            for item in self.field_alignments
            if item.ground_truth_field_id is not None
        ]
        if len(extraction_ids) != len(set(extraction_ids)):
            raise ValueError("an extraction field may appear in only one alignment")
        if len(ground_truth_ids) != len(set(ground_truth_ids)):
            raise ValueError("a ground-truth field may appear in only one alignment")
        if self.status == "complete":
            if self.ground_truth_record_id is None or self.metrics is None:
                raise ValueError("complete evaluations require ground truth and metrics")
            if (
                self.schema_version != "1.2.0"
                and self.metrics.missing_field_rate is not None
            ):
                raise ValueError(
                    "missing_field_rate requires evaluation schema version 1.2.0"
                )
            if not self.field_alignments:
                raise ValueError("complete evaluations require field alignments")
            eligible_fields = sum(
                item.ground_truth_field_id is not None
                for item in self.field_alignments
            )
            missed_fields = sum(
                item.alignment_status == "missed_extraction"
                for item in self.field_alignments
            )
            unmatched_predictions = sum(
                item.alignment_status == "unmatched_prediction"
                for item in self.field_alignments
            )
            if self.metrics.eligible_field_count != eligible_fields:
                raise ValueError("eligible_field_count does not match alignments")
            if self.metrics.missed_ground_truth_fields != missed_fields:
                raise ValueError("missed field count does not match alignments")
            if self.metrics.unmatched_predictions != unmatched_predictions:
                raise ValueError("unmatched prediction count does not match alignments")
            if self.schema_version == "1.2.0":
                expected_missing_rate = (
                    missed_fields / eligible_fields if eligible_fields else None
                )
                if self.metrics.missing_field_rate != expected_missing_rate:
                    raise ValueError("missing_field_rate does not match alignments")
            measured_values = {
                "exact_string_accuracy": self.metrics.exact_string_accuracy,
                "field_specific_normalized_accuracy": (
                    self.metrics.field_specific_normalized_accuracy
                ),
                **(
                    {"missing_field_rate": self.metrics.missing_field_rate}
                    if self.schema_version == "1.2.0"
                    else {}
                ),
                "wrong_field_flag_rate": self.metrics.wrong_field_flag_rate,
                "false_positive_flag_rate": self.metrics.false_positive_flag_rate,
                "processing_time_per_page_ms": self.processing_time_per_page_ms,
                "human_review_active_duration_ms": (
                    self.human_review_active_duration_ms
                ),
            }
            for name, value in measured_values.items():
                reason = self.metric_unavailability_reasons.get(name)
                if value is None and (reason is None or not reason.strip()):
                    raise ValueError(
                        f"null {name} requires a metric unavailability reason"
                    )
                if value is not None and reason is not None:
                    raise ValueError(
                        f"available {name} cannot have an unavailability reason"
                    )
        elif self.metrics is not None:
            raise ValueError("metrics cannot be reported before evaluation is complete")
        elif self.metric_unavailability_reasons:
            raise ValueError(
                "metric unavailability reasons cannot be reported before evaluation is complete"
            )
        return self
