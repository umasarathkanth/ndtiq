import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image
from pydantic import ValidationError

from app.ocr.client import (
    BoundingBox,
    OCRResult,
    OCRServiceConnectionError,
    OCRServiceTimeoutError,
    OCRWord,
    TimedOCRResult,
)
from app.pipeline.service import (
    DocumentProcessingError,
    DocumentProcessingService,
    ExtractionRecordBuildError,
    PageOCRFailure,
)
from app.pipeline.storage import (
    ExtractionRecordConflictError,
    ExtractionStorageError,
    ExtractionStore,
)
from app.preprocessing.image_processor import ImageTransform
from app.validation.extraction import ExtractionRecord
from app.annotation.sources import SourceDocumentError


def image_bytes(image_format: str = "PNG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (300, 200), color="white").save(output, format=image_format)
    return output.getvalue()


def pdf_bytes(page_count: int = 1) -> bytes:
    document = fitz.open()
    for _ in range(page_count):
        document.new_page(width=200, height=120)
    result = document.tobytes()
    document.close()
    return result


def ocr_result(
    words: list[tuple[str, int, int, float | None]],
    text: str | None = None,
) -> OCRResult:
    records = tuple(
        OCRWord(
            text=word,
            confidence=confidence,
            bounding_box=BoundingBox(x=x, y=y, width=max(4, len(word) * 6), height=10),
        )
        for word, x, y, confidence in words
    )
    return OCRResult(
        text=text if text is not None else " ".join(word for word, _, _, _ in words),
        words=records,
        word_count=len(records),
    )


def standard_page_result() -> OCRResult:
    return ocr_result(
        [
            ("Inspection", 10, 10, 92.0),
            ("ID:", 78, 10, 90.0),
            ("UT-001", 102, 10, 88.0),
            ("Material", 10, 40, 84.0),
            ("CS", 102, 40, 80.0),
            ("Method", 10, 70, 50.0),
            ("UT", 102, 70, 48.0),
        ],
        "Inspection ID: UT-001\nMaterial CS\nMethod UT",
    )


class DocumentProcessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ExtractionStore(Path(self.temporary_directory.name) / "extracted")
        self.endpoint_environment = patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""})
        self.endpoint_environment.start()
        self.addCleanup(self.endpoint_environment.stop)
        self.addCleanup(self.temporary_directory.cleanup)

    def service(self, recognizer) -> DocumentProcessingService:
        return DocumentProcessingService(store=self.store, ocr_recognizer=recognizer)

    @staticmethod
    def timed(result: OCRResult, preprocessing_ms: int = 2, ocr_ms: int = 3):
        return TimedOCRResult(
            result=result,
            preprocessing_duration_ms=preprocessing_ms,
            ocr_duration_ms=ocr_ms,
        )

    def test_processes_jpeg_and_png_and_preserves_word_evidence(self) -> None:
        for filename, image_format in (("report.jpg", "JPEG"), ("report.png", "PNG")):
            with self.subTest(filename=filename):
                result = standard_page_result()
                record = self.service(
                    lambda _page_bytes, result=result: self.timed(result)
                ).process_bytes(filename, image_bytes(image_format))

                self.assertEqual(record.document_metadata.page_count, 1)
                self.assertEqual(
                    record.ocr_snapshot.text_ocr,
                    result.text,
                )
                self.assertEqual(
                    [word.text_ocr for word in record.ocr_snapshot.word_records],
                    [word.text for word in result.words],
                )
                self.assertEqual(
                    record.ocr_snapshot.word_records[0].ocr_confidence,
                    result.words[0].confidence,
                )
                self.assertEqual(
                    record.ocr_snapshot.word_records[0].source_bbox.x,
                    result.words[0].bounding_box.x,
                )
                self.assertEqual(
                    [
                        word.word_index
                        for word in record.ocr_snapshot.word_records
                    ],
                    list(range(result.word_count)),
                )
                inspection_id = next(
                    field
                    for section in record.sections
                    for field in section.fields
                    if field.normalized_label == "inspection_id"
                )
                self.assertEqual(inspection_id.label_ocr, "Inspection ID:")
                self.assertEqual(inspection_id.raw_value_ocr, "UT-001")
                self.assertEqual(inspection_id.extracted_value, "UT-001")
                self.assertEqual(inspection_id.source_word_indices, [0, 1, 2])
                self.assertEqual(inspection_id.bounding_box.x, 10)
                self.assertEqual(inspection_id.bounding_box.width, 128)
                self.assertIsNone(inspection_id.extraction_confidence)

    def test_process_file_reads_a_local_copy_without_modifying_it(self) -> None:
        source_path = Path(self.temporary_directory.name) / "local.png"
        original_bytes = image_bytes()
        source_path.write_bytes(original_bytes)
        record = self.service(
            lambda _page: self.timed(standard_page_result())
        ).process_file(source_path)

        self.assertEqual(source_path.read_bytes(), original_bytes)
        self.assertEqual(record.document_metadata.source_filename, "local.png")

    def test_processes_single_and_multi_page_pdfs_in_page_order(self) -> None:
        for page_count in (1, 2):
            with self.subTest(page_count=page_count):
                calls = []

                def recognize(page_image: bytes) -> TimedOCRResult:
                    calls.append(page_image)
                    result = ocr_result(
                        [(f"Page{len(calls)}", 10, 10, 90.0)]
                    )
                    return self.timed(result)

                record = self.service(recognize).process_bytes(
                    "report.pdf",
                    pdf_bytes(page_count),
                )

                self.assertEqual(record.document_metadata.page_count, page_count)
                self.assertEqual(len(calls), page_count)
                self.assertEqual(
                    [dimension.page_number for dimension in record.page_dimensions],
                    list(range(1, page_count + 1)),
                )
                self.assertEqual(
                    [word.page_number for word in record.ocr_snapshot.word_records],
                    list(range(1, page_count + 1)),
                )

    def test_rejects_unsupported_and_mismatched_file_content(self) -> None:
        service = self.service(lambda _page: self.timed(standard_page_result()))
        with self.assertRaises(SourceDocumentError):
            service.process_bytes("report.txt", b"plain text")
        with self.assertRaisesRegex(SourceDocumentError, "does not match"):
            service.process_bytes("report.pdf", image_bytes("PNG"))
        with self.assertRaises(SourceDocumentError):
            service.process_bytes("report.jpg", b"not an image")

    def test_rejects_corrupt_images_and_pdfs(self) -> None:
        service = self.service(lambda _page: self.timed(standard_page_result()))
        with self.assertRaises(SourceDocumentError):
            service.process_bytes("corrupt.jpg", b"\xff\xd8\xff" + b"bad")
        with self.assertRaises(SourceDocumentError):
            service.process_bytes("corrupt.pdf", b"%PDF-1.7\ninvalid")

        class EmptyPDF:
            needs_pass = False
            page_count = 0

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with patch("app.annotation.sources.fitz.open", return_value=EmptyPDF()):
            with self.assertRaisesRegex(SourceDocumentError, "no pages"):
                service.process_bytes("empty.pdf", b"%PDF-1.7\n")

    def test_ocr_service_failure_identifies_page_and_creates_no_record(self) -> None:
        failures = (
            OCRServiceConnectionError("Could not connect to the OCR service."),
            OCRServiceTimeoutError("OCR service request timed out."),
        )
        for error in failures:
            with self.subTest(error=type(error).__name__):
                def unavailable(
                    _page: bytes,
                    failure=error,
                ) -> TimedOCRResult:
                    raise failure

                with self.assertRaisesRegex(PageOCRFailure, "page 1"):
                    self.service(unavailable).process_bytes(
                        "report.png",
                        image_bytes(),
                    )
        self.assertEqual(list(self.store.storage_directory.glob("*/*.json")), [])

    def test_ocr_failure_on_later_pdf_page_fails_the_document(self) -> None:
        calls = 0

        def fail_second_page(_page: bytes) -> TimedOCRResult:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OCRServiceConnectionError("Could not connect to the OCR service.")
            return self.timed(standard_page_result())

        with self.assertRaisesRegex(PageOCRFailure, "page 2"):
            self.service(fail_second_page).process_bytes("report.pdf", pdf_bytes(2))
        self.assertEqual(list(self.store.storage_directory.glob("*/*.json")), [])

    def test_invalid_ocr_boxes_fail_contract_validation_without_saving(self) -> None:
        invalid_result = ocr_result([("Inspection", 500, 10, 90.0)])
        with self.assertRaises(ExtractionRecordBuildError):
            self.service(lambda _page: self.timed(invalid_result)).process_bytes(
                "report.png",
                image_bytes(),
            )
        self.assertEqual(list(self.store.storage_directory.glob("*/*.json")), [])

    def test_missing_and_repeated_fields_are_explicitly_flagged(self) -> None:
        missing_record = self.service(
            lambda _page: self.timed(ocr_result([("Unrelated", 10, 10, 90.0)]))
        ).process_bytes("missing.png", image_bytes())
        self.assertEqual(missing_record.sections[0].fields, [])
        self.assertEqual(len(missing_record.review_flags), 6)
        self.assertTrue(
            all(flag.severity == "high" for flag in missing_record.review_flags)
        )

        repeated_result = ocr_result(
            [
                ("Material:", 10, 10, 90.0),
                ("CS", 70, 10, 90.0),
                ("Material:", 150, 10, 90.0),
                ("SS", 220, 10, 90.0),
            ]
        )
        repeated_record = self.service(
            lambda _page: self.timed(repeated_result)
        ).process_bytes("repeated.png", image_bytes())
        material_fields = [
            field
            for section in repeated_record.sections
            for field in section.fields
            if field.normalized_label == "material"
        ]
        self.assertEqual([field.raw_value_ocr for field in material_fields], ["CS", "SS"])
        self.assertTrue(all(field.extracted_value is None for field in material_fields))
        self.assertTrue(
            all(
                field.initial_review_recommendation.value == "ambiguous"
                for field in material_fields
            )
        )

    def test_field_validation_is_separate_from_preserved_ocr_value(self) -> None:
        result = ocr_result(
            [
                ("Inspection", 10, 10, 91.0),
                ("Date:", 78, 10, 92.0),
                ("31.02.2025", 125, 10, 93.0),
            ],
            "Inspection Date: 31.02.2025",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "invalid-date.png",
            image_bytes(),
        )
        field = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "inspection_date"
        )

        self.assertEqual(field.raw_value_ocr, "31.02.2025")
        self.assertIsNone(field.extracted_value)
        self.assertEqual(field.field_validation.status, "warning")
        self.assertTrue(any("calendar date" in item for item in field.field_validation.messages))
        self.assertTrue(
            any("field validation requires review" in flag.flag for flag in record.review_flags)
        )

    def test_preprocessing_transform_is_stored_separately_from_ocr_evidence(self) -> None:
        transform = ImageTransform(
            source_width_px=300,
            source_height_px=200,
            processed_width_px=300,
            processed_height_px=200,
            exif_orientation=1,
            deskew_correction_degrees=2.5,
            deskew_status="deskewed",
            source_to_processed=(1, 0, 0, 0, 1, 0),
        )
        timed = TimedOCRResult(
            result=standard_page_result(),
            preprocessing_duration_ms=2,
            ocr_duration_ms=3,
            preprocessing_transform=transform,
        )

        record = self.service(lambda _page: timed).process_bytes(
            "deskewed.png",
            image_bytes(),
        )

        stored = record.ocr_snapshot.preprocessing_transforms[0]
        self.assertEqual(stored.page_number, 1)
        self.assertEqual(stored.deskew_correction_degrees, 2.5)
        self.assertEqual(stored.deskew_status, "deskewed")
        self.assertEqual(stored.source_to_processed_affine, (1, 0, 0, 0, 1, 0))

    def test_configured_ocr_threshold_is_validated_and_persisted(self) -> None:
        with patch.dict(os.environ, {"NDTIQ_OCR_CONFIDENCE_THRESHOLD": "91"}):
            record = self.service(
                lambda _page: self.timed(standard_page_result())
            ).process_bytes("threshold.png", image_bytes())

        self.assertEqual(record.confidence_policy.threshold, 91)
        self.assertTrue(
            all(
                field.confidence_flag.value == "low"
                for field in record.sections[0].fields
            )
        )

        with patch.dict(os.environ, {"NDTIQ_OCR_CONFIDENCE_THRESHOLD": "invalid"}):
            with self.assertRaisesRegex(DocumentProcessingError, "must be an integer"):
                self.service(
                    lambda _page: self.timed(standard_page_result())
                ).process_bytes("bad-threshold.png", image_bytes())

    def test_next_line_value_uses_layout_and_is_marked_for_review(self) -> None:
        result = ocr_result(
            [
                ("Component", 10, 10, 91.0),
                ("Tank", 10, 25, 92.0),
            ],
            "Component\nTank",
        )
        record = self.service(
            lambda _page: self.timed(result)
        ).process_bytes("next-line.png", image_bytes())
        component = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "component_name"
        )

        self.assertEqual(component.raw_value_ocr, "Tank")
        self.assertIsNone(component.extracted_value)
        self.assertEqual(component.source_word_indices, [0, 1])
        self.assertEqual(
            component.initial_review_recommendation.value,
            "needs_human_review",
        )
        self.assertIn("next visual line", component.review_note)

    def test_large_horizontal_gap_does_not_absorb_adjacent_column_words(self) -> None:
        result = ocr_result(
            [
                ("Material", 10, 10, 91.0),
                ("CS", 150, 10, 92.0),
                ("Other", 220, 10, 93.0),
            ]
        )
        record = self.service(
            lambda _page: self.timed(result)
        ).process_bytes("columns.png", image_bytes())
        material = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "material"
        )

        self.assertEqual(material.raw_value_ocr, "CS")
        self.assertIsNone(material.extracted_value)
        self.assertEqual(material.source_word_indices, [0, 1])
        self.assertEqual(
            material.initial_review_recommendation.value,
            "needs_human_review",
        )
        self.assertTrue(
            any("Large horizontal gap" in flag.flag for flag in record.review_flags)
        )

    def test_method_value_is_not_mistaken_for_a_second_method_label(self) -> None:
        result = ocr_result(
            [
                ("METHOD", 10, 10, 95.0),
                ("OF", 58, 10, 95.0),
                ("TESTING:", 76, 10, 95.0),
                ("Pulse", 134, 10, 95.0),
                ("Echo", 170, 10, 95.0),
                ("Method", 200, 10, 95.0),
            ],
            "METHOD OF TESTING: Pulse Echo Method",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "method-label.png",
            image_bytes(),
        )
        method_fields = [
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "ndt_method"
        ]

        self.assertEqual(len(method_fields), 1)
        self.assertEqual(method_fields[0].label_ocr, "METHOD OF TESTING:")
        self.assertEqual(method_fields[0].raw_value_ocr, "Pulse Echo Method")
        self.assertEqual(method_fields[0].extracted_value, "Pulse Echo Method")

    def test_explicit_label_delimiter_supports_a_wider_value_gap(self) -> None:
        result = ocr_result(
            [
                ("Method", 10, 10, 95.0),
                ("Testing", 58, 10, 95.0),
                ("|:", 120, 10, 95.0),
                ("Pulse", 150, 10, 95.0),
                ("Echo", 186, 10, 95.0),
                ("Method", 216, 10, 95.0),
            ],
            "Method Testing |: Pulse Echo Method",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "delimited-method.png",
            image_bytes(),
        )
        method = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "ndt_method"
        )

        self.assertEqual(method.raw_value_ocr, "Pulse Echo Method")
        self.assertEqual(method.extracted_value, "Pulse Echo Method")
        self.assertEqual(method.initial_review_recommendation.value, "pending_review")

    def test_small_vertical_baseline_differences_stay_on_the_same_visual_line(self) -> None:
        result = ocr_result(
            [
                ("Material:", 10, 10, 95.0),
                ("CS", 80, 18, 95.0),
            ],
            "Material: CS",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "baseline-offset.png",
            image_bytes(),
        )
        material = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "material"
        )

        self.assertEqual(material.raw_value_ocr, "CS")
        self.assertEqual(material.extracted_value, "CS")

    def test_table_headings_are_not_extracted_as_an_inspection_result(self) -> None:
        result = ocr_result(
            [
                ("Indication", 10, 10, 93.0),
                ("Rating", 76, 10, 93.0),
                ("Class", 120, 10, 93.0),
                ("Echo", 170, 10, 93.0),
                ("Height", 200, 10, 93.0),
                ("Result", 210, 10, 93.0),
                ("Remarks", 250, 10, 93.0),
            ],
            "Indication Rating Class Echo Height Result Remarks",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "result-heading.png",
            image_bytes(),
        )
        result_fields = [
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "inspection_result"
        ]

        self.assertEqual(result_fields, [])
        self.assertTrue(
            any(
                "Expected UT field label not found: inspection_result"
                in flag.flag
                for flag in record.review_flags
            )
        )

    def test_non_value_material_heading_is_preserved_as_raw_but_not_extracted(self) -> None:
        result = ocr_result(
            [
                ("Material:", 10, 10, 95.0),
                ("Wedge", 80, 10, 95.0),
                ("Detail", 120, 10, 95.0),
            ],
            "Material: Wedge Detail",
        )

        record = self.service(lambda _page: self.timed(result)).process_bytes(
            "material-heading.png",
            image_bytes(),
        )
        material = next(
            field
            for section in record.sections
            for field in section.fields
            if field.normalized_label == "material"
        )

        self.assertEqual(material.raw_value_ocr, "Wedge Detail")
        self.assertIsNone(material.extracted_value)
        self.assertEqual(material.field_validation.status, "warning")

    def test_records_are_validated_saved_immutably_and_repeated_runs_get_new_ids(self) -> None:
        source = image_bytes()
        process = self.service(
            lambda _page: self.timed(standard_page_result())
        )
        first = process.process_bytes("repeat.png", source)
        second = process.process_bytes("repeat.png", source)

        self.assertEqual(first.document_id, second.document_id)
        self.assertNotEqual(first.extraction_record_id, second.extraction_record_id)
        self.assertIsInstance(ExtractionRecord.model_validate(first.model_dump()), ExtractionRecord)
        first_path = (
            self.store.storage_directory
            / first.document_id
            / f"{first.extraction_record_id}.json"
        )
        second_path = (
            self.store.storage_directory
            / second.document_id
            / f"{second.extraction_record_id}.json"
        )
        self.assertTrue(second_path.is_file())
        original_bytes = first_path.read_bytes()
        with self.assertRaises(ExtractionRecordConflictError):
            self.store.save_record(first)
        self.assertEqual(first_path.read_bytes(), original_bytes)
        self.assertEqual(json.loads(original_bytes)["record_type"], "extraction")

    def test_unsafe_document_and_record_ids_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate({"record_type": "invalid"})

        invalid_store = ExtractionStore(Path(self.temporary_directory.name) / "other")
        with self.assertRaises(ValueError):
            invalid_store._document_directory("../outside")
        with self.assertRaises(ExtractionStorageError):
            invalid_store.save_record(None)

        record = self.service(
            lambda _page: self.timed(standard_page_result())
        ).process_bytes("unsafe.png", image_bytes())
        record.extraction_record_id = "../outside"
        with self.assertRaisesRegex(ValueError, "extraction_record_id"):
            self.store.save_record(record)

    def test_external_ocr_endpoint_is_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {"NDTIQ_OCR_SERVICE_URL": "https://ocr.example.invalid/api"},
        ):
            with self.assertRaisesRegex(DocumentProcessingError, "loopback"):
                self.service(
                    lambda _page: self.timed(standard_page_result())
                ).process_bytes("report.png", image_bytes())

    def test_processing_durations_are_measured_by_stage(self) -> None:
        times = iter(
            [
                0,
                1_000_000,
                5_000_000,
                6_000_000,
                9_000_000,
                10_000_000,
                14_000_000,
                20_000_000,
            ]
        )
        with patch("app.pipeline.service.perf_counter_ns", side_effect=lambda: next(times)):
            record = self.service(
                lambda _page: self.timed(
                    standard_page_result(),
                    preprocessing_ms=2,
                    ocr_ms=3,
                )
            ).process_bytes("timed.png", image_bytes())

        self.assertEqual(record.processing.preprocessing_duration_ms, 6)
        self.assertEqual(record.processing.ocr_duration_ms, 3)
        self.assertEqual(record.processing.extraction_duration_ms, 3)
        self.assertEqual(record.processing.validation_duration_ms, 4)
        self.assertEqual(record.processing.total_processing_duration_ms, 20)
        self.assertIsNone(record.processing.ocr_engine_version)


if __name__ == "__main__":
    unittest.main()
