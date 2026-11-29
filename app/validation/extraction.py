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
    BoundingBox,
    ConfidenceFlag,
    ConfidenceScore,
    ContractRecord,
    ContractModel,
    InitialReviewRecommendation,
    NonNegativeInt,
    PageDimensions,
    PositiveInt,
    ReviewStatus,
)
from app.validation.ut_fields import FieldValidation


class DocumentTypeMetadata(ContractModel):
    raw_ocr: StrictStr
    interpretation: StrictStr
    review_status: ReviewStatus


class DocumentMetadata(ContractModel):
    document_id: Annotated[StrictStr, Field(min_length=1)]
    source_filename: Annotated[StrictStr, Field(min_length=1)]
    document_type: DocumentTypeMetadata
    page_count: PositiveInt
    source_image_dimensions_px: dict[str, PositiveInt]

    @model_validator(mode="after")
    def validates_dimensions(self) -> "DocumentMetadata":
        if set(self.source_image_dimensions_px) != {"width", "height"}:
            raise ValueError("source_image_dimensions_px requires width and height")
        return self


class ExtractionField(ContractModel):
    field_id: Annotated[StrictStr, Field(min_length=1)]
    label_ocr: StrictStr
    normalized_label: StrictStr | None
    raw_value_ocr: StrictStr | None
    extracted_value: StrictStr | None
    extraction_confidence: ConfidenceScore | None = None
    field_validation: FieldValidation | None = None
    page_number: PositiveInt
    bounding_box: BoundingBox
    ocr_confidence: ConfidenceScore | None
    confidence_flag: ConfidenceFlag
    initial_review_recommendation: InitialReviewRecommendation
    review_note: StrictStr | None
    source_word_indices: list[NonNegativeInt]

    @field_validator("ocr_confidence", "extraction_confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a finite number or null")
        return value

    @model_validator(mode="after")
    def unique_source_word_indices(self) -> "ExtractionField":
        if len(self.source_word_indices) != len(set(self.source_word_indices)):
            raise ValueError("source_word_indices must be unique within a field")
        return self


class ExtractionSection(ContractModel):
    section_name: Annotated[StrictStr, Field(min_length=1)]
    fields: list[ExtractionField]


class OCRWordRecord(ContractModel):
    word_index: NonNegativeInt
    page_number: PositiveInt
    text_ocr: StrictStr
    ocr_confidence: ConfidenceScore | None
    source_bbox: BoundingBox
    redacted: StrictBool

    @field_validator("ocr_confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a finite number or null")
        return value


class WordTextMapping(ContractModel):
    text_whitespace_tokens_match_word_records: StrictBool
    token_assignment_exactly_once: StrictBool
    word_indexing: StrictStr


class CoordinateLineReconstruction(ContractModel):
    status: StrictStr
    coordinate_cluster_count: NonNegativeInt
    ocr_service_text_line_count: NonNegativeInt
    every_word_assigned_to_one_spatial_cluster_exactly_once: StrictBool
    spatial_clusters_match_service_text_lines: StrictBool
    handling: StrictStr


class PagePreprocessingTransform(ContractModel):
    page_number: PositiveInt
    source_width_px: PositiveInt
    source_height_px: PositiveInt
    processed_width_px: PositiveInt
    processed_height_px: PositiveInt
    exif_orientation: Annotated[NonNegativeInt, Field(le=8)]
    deskew_correction_degrees: FiniteFloat
    deskew_status: StrictStr
    source_to_processed_affine: tuple[FiniteFloat, ...]

    @field_validator("source_to_processed_affine")
    @classmethod
    def affine_has_six_values(
        cls,
        value: tuple[float, ...],
    ) -> tuple[float, ...]:
        if len(value) != 6:
            raise ValueError("source_to_processed_affine requires six values")
        return value


class OCRSnapshot(ContractModel):
    text_ocr: StrictStr
    word_records: list[OCRWordRecord]
    word_count_reported: NonNegativeInt
    word_record_count: NonNegativeInt
    redacted_word_record_count: NonNegativeInt
    word_text_mapping: WordTextMapping
    coordinate_line_reconstruction: CoordinateLineReconstruction
    privacy_redactions: list[StrictStr]
    preprocessing_transforms: list[PagePreprocessingTransform] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validates_word_counts(self) -> "OCRSnapshot":
        actual_count = len(self.word_records)
        if self.word_count_reported != actual_count:
            raise ValueError("word_count_reported does not match word_records")
        if self.word_record_count != actual_count:
            raise ValueError("word_record_count does not match word_records")
        if not 0 <= self.redacted_word_record_count <= actual_count:
            raise ValueError("redacted_word_record_count is out of range")
        if self.redacted_word_record_count != sum(
            word.redacted for word in self.word_records
        ):
            raise ValueError("redacted_word_record_count does not match word records")
        indices = [word.word_index for word in self.word_records]
        if len(indices) != len(set(indices)):
            raise ValueError("OCR word indices must be unique")
        return self


class ReviewFlag(ContractModel):
    flag: Annotated[StrictStr, Field(min_length=1)]
    severity: Literal["high", "medium", "informational"]


class ConfidencePolicy(ContractModel):
    score_semantics: StrictStr
    field_score_source: StrictStr
    confidence_flag_rules: dict[ConfidenceFlag, StrictStr]
    threshold: Annotated[NonNegativeInt, Field(le=100)]
    threshold_status: Literal["provisional"]
    threshold_validation: StrictStr


class TableRecord(ContractModel):
    section_name: Annotated[StrictStr, Field(min_length=1)]
    heading_ocr: StrictStr | None = None
    header_text_ocr: list[StrictStr]
    rows: list[dict[str, Any]]
    source_bbox: BoundingBox
    page_number: PositiveInt = 1
    source_text_line_numbers: list[NonNegativeInt]
    extraction_status: Literal[
        "not_reconstructed", "partially_reconstructed", "reconstructed"
    ]
    review_note: StrictStr
    review_status: ReviewStatus


class UnstructuredObservation(ContractModel):
    category: Annotated[StrictStr, Field(min_length=1)]
    raw_text_ocr: StrictStr
    page_number: PositiveInt
    source_bbox: BoundingBox
    ocr_confidence: ConfidenceScore | None
    review_status: ReviewStatus

    @field_validator("ocr_confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a finite number or null")
        return value


class ProcessingMetadata(ContractModel):
    preprocessing_duration_ms: NonNegativeInt | None
    ocr_duration_ms: NonNegativeInt | None
    extraction_duration_ms: NonNegativeInt | None
    validation_duration_ms: NonNegativeInt | None
    total_processing_duration_ms: NonNegativeInt | None
    ocr_engine_version: StrictStr | None


class ExtractionRecord(ContractRecord):
    record_type: Literal["extraction"]
    extraction_record_id: Annotated[StrictStr, Field(min_length=1)]
    document_metadata: DocumentMetadata
    page_dimensions: list[PageDimensions]
    processing: ProcessingMetadata
    sections: list[ExtractionSection]
    tables: list[TableRecord]
    unstructured_text: list[UnstructuredObservation]
    ocr_snapshot: OCRSnapshot
    review_flags: list[ReviewFlag]
    confidence_policy: ConfidencePolicy
    field_value_policy: StrictStr
    review_status_policy: dict[ReviewStatus, StrictStr]

    @model_validator(mode="after")
    def validates_document_references(self) -> "ExtractionRecord":
        if self.document_metadata.document_id != self.document_id:
            raise ValueError("document_id does not match document_metadata")
        if len(self.page_dimensions) != self.document_metadata.page_count:
            raise ValueError("page_dimensions must cover every document page")
        dimensions = {page.page_number: page for page in self.page_dimensions}
        if len(dimensions) != len(self.page_dimensions):
            raise ValueError("page_dimensions contains duplicate page numbers")
        if set(dimensions) != set(range(1, self.document_metadata.page_count + 1)):
            raise ValueError("page_dimensions page numbers must be one-based and complete")

        word_by_index = {word.word_index: word for word in self.ocr_snapshot.word_records}
        field_ids: list[str] = []
        for section in self.sections:
            for field in section.fields:
                field_ids.append(field.field_id)
                self._validate_box(field.page_number, field.bounding_box, dimensions)
                for word_index in field.source_word_indices:
                    word = word_by_index.get(word_index)
                    if word is None or word.page_number != field.page_number:
                        raise ValueError(
                            f"field {field.field_id} references an unknown OCR word"
                        )
                expected_flag = (
                    ConfidenceFlag.UNAVAILABLE
                    if field.ocr_confidence is None
                    else ConfidenceFlag.LOW
                    if field.ocr_confidence < self.confidence_policy.threshold
                    else ConfidenceFlag.NORMAL
                )
                if field.confidence_flag != expected_flag:
                    raise ValueError(
                        f"field {field.field_id} confidence_flag conflicts with its score"
                    )

        if len(field_ids) != len(set(field_ids)):
            raise ValueError("field_id values must be unique within an extraction record")

        for word in self.ocr_snapshot.word_records:
            self._validate_box(word.page_number, word.source_bbox, dimensions)
        for table in self.tables:
            self._validate_box(table.page_number, table.source_bbox, dimensions)
        for observation in self.unstructured_text:
            self._validate_box(
                observation.page_number, observation.source_bbox, dimensions
            )
        return self

    @staticmethod
    def _validate_box(
        page_number: int,
        box: BoundingBox,
        dimensions: dict[int, PageDimensions],
    ) -> None:
        page = dimensions.get(page_number)
        if page is None:
            raise ValueError("bounding box references an unknown page")
        if box.x + box.width > page.width_px or box.y + box.height > page.height_px:
            raise ValueError("bounding box exceeds page dimensions")
