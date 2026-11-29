import ipaddress
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Callable
from urllib.parse import urlsplit

from pydantic import ValidationError

from app.annotation.sources import SourceDocumentError, load_source_bytes
from app.ocr.client import (
    DEFAULT_OCR_SERVICE_URL,
    OCRClientError,
    OCRResult,
    TimedOCRResult,
    recognize_image_with_timings,
)
from app.pipeline.storage import ExtractionStore
from app.pipeline.ut_extractor import extract_ut_candidates
from app.preprocessing.image_processor import ImagePreprocessingError, ImageTransform
from app.validation.extraction import ExtractionRecord
from app.validation.types import (
    ConfidenceFlag,
    ReviewStatus,
)


class DocumentProcessingError(RuntimeError):
    """Raised when a source document cannot produce a complete extraction."""


class PageOCRFailure(DocumentProcessingError):
    """Raised when OCR fails for a specific document page."""


class ExtractionRecordBuildError(DocumentProcessingError):
    """Raised when OCR evidence cannot satisfy the extraction contract."""


class DocumentProcessingService:
    def __init__(
        self,
        *,
        store: ExtractionStore | None = None,
        ocr_recognizer: Callable[[bytes], TimedOCRResult] | None = None,
    ) -> None:
        self.store = store or ExtractionStore()
        self.ocr_recognizer = (
            ocr_recognizer
            if ocr_recognizer is not None
            else recognize_image_with_timings
        )

    def process_file(self, source_path: Path | str) -> ExtractionRecord:
        processing_started = perf_counter_ns()
        path = Path(source_path)
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise SourceDocumentError(
                "The selected source file could not be read."
            ) from exc
        return self._process_bytes(path.name, content, processing_started)

    def process_bytes(self, filename: str, content: bytes) -> ExtractionRecord:
        return self._process_bytes(filename, content, perf_counter_ns())

    def _process_bytes(
        self,
        filename: str,
        content: bytes,
        processing_started: int,
    ) -> ExtractionRecord:
        source_started = perf_counter_ns()
        source = load_source_bytes(filename, content)
        source_loading_ms = _elapsed_ms(source_started, perf_counter_ns())
        _require_local_ocr_endpoint()
        confidence_threshold = _configured_ocr_confidence_threshold()

        page_results = []
        preprocessing_transforms = []
        preprocessing_ms = source_loading_ms
        ocr_ms = 0
        for page in source.pages:
            try:
                timed_result = self.ocr_recognizer(page.image_bytes)
            except (ImagePreprocessingError, OCRClientError) as exc:
                raise PageOCRFailure(
                    f"OCR failed on page {page.page_number}: {exc} "
                    "Check that the local Docker OCR service is running."
                ) from None
            if not isinstance(timed_result, TimedOCRResult):
                raise PageOCRFailure(
                    f"OCR returned an invalid result for page {page.page_number}."
                )
            if (
                not isinstance(timed_result.result, OCRResult)
                or timed_result.result.word_count != len(timed_result.result.words)
                or type(timed_result.preprocessing_duration_ms) is not int
                or timed_result.preprocessing_duration_ms < 0
                or type(timed_result.ocr_duration_ms) is not int
                or timed_result.ocr_duration_ms < 0
            ):
                raise PageOCRFailure(
                    f"OCR returned invalid evidence or timings for page {page.page_number}."
                )
            transform = timed_result.preprocessing_transform
            if transform is not None and not isinstance(transform, ImageTransform):
                raise PageOCRFailure(
                    f"OCR returned invalid preprocessing metadata for page {page.page_number}."
                )
            if transform is not None:
                if (
                    transform.source_width_px != page.width_px
                    or transform.source_height_px != page.height_px
                ):
                    raise PageOCRFailure(
                        f"Preprocessing metadata does not match page {page.page_number}."
                    )
                preprocessing_transforms.append(
                    {
                        "page_number": page.page_number,
                        "source_width_px": transform.source_width_px,
                        "source_height_px": transform.source_height_px,
                        "processed_width_px": transform.processed_width_px,
                        "processed_height_px": transform.processed_height_px,
                        "exif_orientation": transform.exif_orientation,
                        "deskew_correction_degrees": (
                            transform.deskew_correction_degrees
                        ),
                        "deskew_status": transform.deskew_status,
                        "source_to_processed_affine": (
                            transform.source_to_processed
                        ),
                    }
                )
            page_results.append((page.page_number, timed_result.result))
            preprocessing_ms += timed_result.preprocessing_duration_ms
            ocr_ms += timed_result.ocr_duration_ms

        extraction_started = perf_counter_ns()
        record_id = self.store.new_record_id()
        candidates = extract_ut_candidates(
            page_results,
            record_id,
            confidence_threshold=confidence_threshold,
        )
        extraction_ms = _elapsed_ms(extraction_started, perf_counter_ns())

        full_ocr_text = "\n\f\n".join(result.text for _, result in page_results)
        ocr_words = []
        for page_number, result in page_results:
            for word in result.words:
                ocr_words.append(
                    {
                        "word_index": len(ocr_words),
                        "page_number": page_number,
                        "text_ocr": word.text,
                        "ocr_confidence": word.confidence,
                        "source_bbox": {
                            "x": word.bounding_box.x,
                            "y": word.bounding_box.y,
                            "width": word.bounding_box.width,
                            "height": word.bounding_box.height,
                        },
                        "redacted": False,
                    }
                )
        words_match_text = full_ocr_text.split() == [
            word["text_ocr"] for word in ocr_words
        ]
        lines_in_text = sum(
            bool(line.strip())
            for _, result in page_results
            for line in result.text.splitlines()
        )
        first_page = source.pages[0]
        raw_document_title = next(
            (
                line
                for line in full_ocr_text.splitlines()
                if line.strip()
            ),
            "",
        )
        document_type_interpretation = (
            "Ultrasonic testing report (tentative)"
            if re.search(r"\bultrasonic\b|\bUT\b", full_ocr_text, re.IGNORECASE)
            else "Document type not confidently identified"
        )

        payload = {
            "schema_version": "1.0.0",
            "record_type": "extraction",
            "document_id": source.document_id,
            "extraction_record_id": record_id,
            "created_at": datetime.now(timezone.utc),
            "document_metadata": {
                "document_id": source.document_id,
                "source_filename": source.filename,
                "document_type": {
                    "raw_ocr": raw_document_title,
                    "interpretation": document_type_interpretation,
                    "review_status": ReviewStatus.NEEDS_HUMAN_REVIEW.value,
                },
                "page_count": len(source.pages),
                "source_image_dimensions_px": {
                    "width": first_page.width_px,
                    "height": first_page.height_px,
                },
            },
            "page_dimensions": [
                page.model_dump(mode="python") for page in source.page_dimensions
            ],
            "processing": {
                "preprocessing_duration_ms": preprocessing_ms,
                "ocr_duration_ms": ocr_ms,
                "extraction_duration_ms": extraction_ms,
                "validation_duration_ms": None,
                "total_processing_duration_ms": None,
                "ocr_engine_version": None,
            },
            "sections": [
                {
                    "section_name": "Ultrasonic testing report fields",
                    "fields": [
                        field.model_dump(mode="python")
                        for field in candidates.fields
                    ],
                }
            ],
            "tables": [],
            "unstructured_text": [],
            "ocr_snapshot": {
                "text_ocr": full_ocr_text,
                "word_records": ocr_words,
                "word_count_reported": len(ocr_words),
                "word_record_count": len(ocr_words),
                "redacted_word_record_count": 0,
                "word_text_mapping": {
                    "text_whitespace_tokens_match_word_records": words_match_text,
                    "token_assignment_exactly_once": words_match_text,
                    "word_indexing": "zero-based; page order, then OCR service order",
                },
                "coordinate_line_reconstruction": {
                    "status": "not_performed",
                    "coordinate_cluster_count": 0,
                    "ocr_service_text_line_count": lines_in_text,
                    "every_word_assigned_to_one_spatial_cluster_exactly_once": False,
                    "spatial_clusters_match_service_text_lines": False,
                    "handling": (
                        "Preserved service text and word boxes; no line reconstruction "
                        "was performed for the OCR snapshot."
                    ),
                },
                "privacy_redactions": [],
                "preprocessing_transforms": preprocessing_transforms,
            },
            "review_flags": [
                flag.model_dump(mode="python")
                for flag in candidates.review_flags
            ],
            "confidence_policy": {
                "score_semantics": (
                    "OCR recognition confidence only; it does not measure extraction "
                    "correctness."
                ),
                "field_score_source": (
                    "Arithmetic mean of non-null OCR word confidence values in the "
                    "candidate's source words."
                ),
                "confidence_flag_rules": {
                    ConfidenceFlag.LOW.value: (
                        f"Mean OCR confidence is below {confidence_threshold}."
                    ),
                    ConfidenceFlag.NORMAL.value: (
                        f"Mean OCR confidence is at least {confidence_threshold}."
                    ),
                    ConfidenceFlag.UNAVAILABLE.value: (
                        "No source word has an OCR confidence value."
                    ),
                },
                "threshold": confidence_threshold,
                "threshold_status": "provisional",
                "threshold_validation": "Not empirically validated for UT reports.",
            },
            "field_value_policy": (
                "Candidate values preserve associated OCR words without correction; "
                "predictions are not verified and are not ground truth."
            ),
            "review_status_policy": {
                ReviewStatus.PENDING_REVIEW.value: (
                    "Candidate is unverified and awaits human review."
                ),
                ReviewStatus.APPROVED.value: (
                    "Reserved for a separate human review action."
                ),
                ReviewStatus.NEEDS_HUMAN_REVIEW.value: (
                    "OCR confidence or layout evidence needs human review."
                ),
                ReviewStatus.AMBIGUOUS.value: (
                    "Repeated or ambiguous labels require human resolution."
                ),
                ReviewStatus.MANUAL_TRANSCRIPTION_REQUIRED.value: (
                    "A value could not be reliably associated with its label."
                ),
            },
        }

        validation_started = perf_counter_ns()
        try:
            record = ExtractionRecord.model_validate(payload)
        except ValidationError:
            raise ExtractionRecordBuildError(
                "OCR evidence failed extraction-record validation. "
                "Check page dimensions and OCR word coordinates."
            ) from None
        validation_ms = _elapsed_ms(validation_started, perf_counter_ns())
        record.processing.validation_duration_ms = validation_ms
        record.processing.total_processing_duration_ms = _elapsed_ms(
            processing_started,
            perf_counter_ns(),
        )
        self.store.save_record(record)
        return record


def _require_local_ocr_endpoint() -> None:
    endpoint = os.getenv("NDTIQ_OCR_SERVICE_URL") or DEFAULT_OCR_SERVICE_URL
    try:
        parsed = urlsplit(endpoint)
        hostname = parsed.hostname
        is_loopback = hostname == "localhost" or (
            hostname is not None and ipaddress.ip_address(hostname).is_loopback
        )
    except ValueError:
        is_loopback = False
        parsed = urlsplit("")
    if parsed.scheme != "http" or not is_loopback:
        raise DocumentProcessingError(
            "The OCR endpoint must use local loopback HTTP; external OCR endpoints "
            "are not permitted for document processing."
        )


def _configured_ocr_confidence_threshold() -> int:
    raw_threshold = os.getenv("NDTIQ_OCR_CONFIDENCE_THRESHOLD", "60")
    try:
        threshold = int(raw_threshold)
    except ValueError as exc:
        raise DocumentProcessingError(
            "NDTIQ_OCR_CONFIDENCE_THRESHOLD must be an integer from 0 to 100."
        ) from exc
    if not 0 <= threshold <= 100:
        raise DocumentProcessingError(
            "NDTIQ_OCR_CONFIDENCE_THRESHOLD must be an integer from 0 to 100."
        )
    return threshold


def _elapsed_ms(started_ns: int, ended_ns: int) -> int:
    return max(0, round((ended_ns - started_ns) / 1_000_000))
