import hashlib
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.annotation.sources import RawSourceRepository
from app.ocr.client import (
    BoundingBox,
    OCRResult,
    OCRServiceConnectionError,
    OCRWord,
    TimedOCRResult,
)
from app.pipeline.service import DocumentProcessingService, PageOCRFailure
from app.pipeline.storage import ExtractionStore
from app.review.extractions import ExtractionRepository
from app.uploads import (
    UploadStorageConflictError,
    UploadStorageError,
    UploadValidationError,
    process_or_reuse_uploaded_source,
    process_uploaded_source,
    save_uploaded_source,
)
import app.uploads as uploads_module

ROOT = Path(__file__).resolve().parents[1]


def image_bytes(image_format: str = "PNG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (300, 200), color="white").save(output, format=image_format)
    return output.getvalue()


def pdf_bytes() -> bytes:
    document = fitz.open()
    document.new_page(width=200, height=120)
    content = document.tobytes()
    document.close()
    return content


def timed_ocr_result(_image: bytes) -> TimedOCRResult:
    words = (
        OCRWord(
            text="Material",
            confidence=91.0,
            bounding_box=BoundingBox(x=10, y=10, width=48, height=10),
        ),
        OCRWord(
            text="CS",
            confidence=92.0,
            bounding_box=BoundingBox(x=70, y=10, width=12, height=10),
        ),
    )
    return TimedOCRResult(
        result=OCRResult(text="Material CS", words=words, word_count=len(words)),
        preprocessing_duration_ms=1,
        ocr_duration_ms=2,
    )


class UploadStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.raw_directory = Path(self.temporary_directory.name) / "raw"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_accepts_jpg_png_and_pdf_and_uses_content_identity(self) -> None:
        for filename, content in (
            ("report.jpg", image_bytes("JPEG")),
            ("report.png", image_bytes("PNG")),
            ("report.pdf", pdf_bytes()),
        ):
            with self.subTest(filename=filename):
                upload = save_uploaded_source(
                    filename,
                    content,
                    raw_directory=self.raw_directory,
                )
                self.assertTrue(upload.path.is_file())
                self.assertEqual(upload.path.parent, self.raw_directory.resolve())
                self.assertTrue(upload.path.name.startswith(upload.document_id))
                self.assertEqual(upload.sha256, hashlib.sha256(content).hexdigest())
                self.assertFalse(upload.duplicate_content)

    def test_rejects_bad_type_mismatched_extension_and_oversized_content(self) -> None:
        with self.assertRaises(UploadValidationError):
            save_uploaded_source(
                "../outside.png",
                image_bytes(),
                raw_directory=self.raw_directory,
            )
        with self.assertRaises(UploadValidationError):
            save_uploaded_source(
                "report.txt",
                b"not a report",
                raw_directory=self.raw_directory,
            )
        with self.assertRaises(UploadValidationError):
            save_uploaded_source(
                "report.pdf",
                image_bytes(),
                raw_directory=self.raw_directory,
            )
        with self.assertRaisesRegex(UploadValidationError, "size limit"):
            save_uploaded_source(
                "report.png",
                image_bytes(),
                raw_directory=self.raw_directory,
                max_size_bytes=10,
            )
        self.assertFalse(self.raw_directory.exists())

    def test_duplicate_content_reuses_source_without_filename_collisions(self) -> None:
        content = image_bytes()
        first = save_uploaded_source(
            "same report.png",
            content,
            raw_directory=self.raw_directory,
        )
        duplicate = save_uploaded_source(
            "a different name.png",
            content,
            raw_directory=self.raw_directory,
        )

        self.assertEqual(duplicate.path, first.path)
        self.assertTrue(duplicate.duplicate_content)
        self.assertEqual(
            [path.name for path in self.raw_directory.iterdir()],
            [first.path.name],
        )
        self.assertEqual(first.path.name, f"{first.document_id}.png")

    def test_annotation_source_repository_loads_a_newly_uploaded_document(self) -> None:
        upload = save_uploaded_source(
            "browser-selected-name.png",
            image_bytes(),
            raw_directory=self.raw_directory,
        )

        loaded = RawSourceRepository(self.raw_directory).load(upload.path.name)

        self.assertEqual(loaded.document_id, upload.document_id)
        self.assertEqual(loaded.filename, upload.path.name)
        self.assertEqual(len(loaded.pages), 1)

    def test_existing_content_addressed_path_is_never_overwritten(self) -> None:
        content = image_bytes()
        upload = save_uploaded_source(
            "report.png",
            content,
            raw_directory=self.raw_directory,
        )
        conflicting_bytes = b"preserve this existing file"
        upload.path.write_bytes(conflicting_bytes)

        with self.assertRaises(UploadStorageConflictError):
            save_uploaded_source(
                "report.png",
                content,
                raw_directory=self.raw_directory,
            )
        self.assertEqual(upload.path.read_bytes(), conflicting_bytes)

    def test_concurrent_duplicate_uploads_never_overwrite_or_duplicate_source(self) -> None:
        content = image_bytes()
        scan_barrier = threading.Barrier(2)
        original_find_duplicate = uploads_module._find_duplicate

        def synchronized_scan(directory: Path, digest: str) -> Path | None:
            result = original_find_duplicate(directory, digest)
            scan_barrier.wait(timeout=5)
            return result

        def upload(browser_filename: str):
            return save_uploaded_source(
                browser_filename,
                content,
                raw_directory=self.raw_directory,
            )

        with patch(
            "app.uploads._find_duplicate",
            side_effect=synchronized_scan,
        ):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(upload, "first.png"),
                    executor.submit(upload, "second.png"),
                ]
                results = []
                safe_conflicts = 0
                for future in futures:
                    try:
                        results.append(future.result())
                    except UploadStorageConflictError:
                        safe_conflicts += 1

        stored_files = list(self.raw_directory.glob("*.png"))
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(len(results) + safe_conflicts, 2)
        self.assertEqual(len(stored_files), 1)
        self.assertEqual(stored_files[0].read_bytes(), content)

    def test_processing_checks_stored_bytes_and_creates_extraction_in_injected_store(
        self,
    ) -> None:
        content = image_bytes()
        upload = save_uploaded_source(
            "inspection.png",
            content,
            raw_directory=self.raw_directory,
        )
        with tempfile.TemporaryDirectory() as output_directory:
            store = ExtractionStore(Path(output_directory) / "extracted")
            service = DocumentProcessingService(
                store=store,
                ocr_recognizer=timed_ocr_result,
            )
            with patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""}):
                record = process_uploaded_source(upload, processor=service)

            self.assertEqual(record.document_id, upload.document_id)
            self.assertEqual(record.document_metadata.source_filename, upload.path.name)
            self.assertTrue(
                (
                    store.storage_directory
                    / record.document_id
                    / f"{record.extraction_record_id}.json"
                ).is_file()
            )
            self.assertEqual(
                len(list((Path(output_directory) / "extracted").glob("*/*.json"))),
                1,
            )

    def test_different_browser_names_reuse_existing_extraction_by_content_id(self) -> None:
        content = image_bytes()
        first_upload = save_uploaded_source(
            "first-browser-name.png",
            content,
            raw_directory=self.raw_directory,
        )
        duplicate_upload = save_uploaded_source(
            "second-browser-name.png",
            content,
            raw_directory=self.raw_directory,
        )
        self.assertTrue(duplicate_upload.duplicate_content)

        with tempfile.TemporaryDirectory() as output_directory:
            store = ExtractionStore(Path(output_directory) / "extracted")
            repository = ExtractionRepository(store.storage_directory)
            service = DocumentProcessingService(
                store=store,
                ocr_recognizer=timed_ocr_result,
            )
            with patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""}):
                first_outcome = process_or_reuse_uploaded_source(
                    first_upload,
                    processor=service,
                    extraction_repository=repository,
                )
                duplicate_outcome = process_or_reuse_uploaded_source(
                    duplicate_upload,
                    processor=service,
                    extraction_repository=repository,
                )

            self.assertFalse(first_outcome.reused_existing_record)
            self.assertTrue(duplicate_outcome.reused_existing_record)
            self.assertEqual(
                duplicate_outcome.record.extraction_record_id,
                first_outcome.record.extraction_record_id,
            )
            self.assertEqual(
                len(list(store.storage_directory.glob("*/*.json"))),
                1,
            )

    def test_concurrent_processing_runs_reuse_the_first_extraction(self) -> None:
        content = image_bytes()
        first_upload = save_uploaded_source(
            "first-session.png",
            content,
            raw_directory=self.raw_directory,
        )
        duplicate_upload = save_uploaded_source(
            "second-session.png",
            content,
            raw_directory=self.raw_directory,
        )
        first_ocr_started = threading.Event()
        release_first_ocr = threading.Event()
        call_guard = threading.Lock()
        recognition_calls = 0

        def delayed_ocr(page: bytes) -> TimedOCRResult:
            nonlocal recognition_calls
            with call_guard:
                recognition_calls += 1
                call_number = recognition_calls
            if call_number == 1:
                first_ocr_started.set()
                if not release_first_ocr.wait(timeout=5):
                    raise TimeoutError("test OCR release timed out")
            return timed_ocr_result(page)

        with tempfile.TemporaryDirectory() as output_directory:
            store = ExtractionStore(Path(output_directory) / "extracted")
            repository = ExtractionRepository(store.storage_directory)
            service = DocumentProcessingService(
                store=store,
                ocr_recognizer=delayed_ocr,
            )
            with (
                patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""}),
                ThreadPoolExecutor(max_workers=2) as executor,
            ):
                first_future = executor.submit(
                    process_or_reuse_uploaded_source,
                    first_upload,
                    processor=service,
                    extraction_repository=repository,
                )
                self.assertTrue(first_ocr_started.wait(timeout=5))
                duplicate_future = executor.submit(
                    process_or_reuse_uploaded_source,
                    duplicate_upload,
                    processor=service,
                    extraction_repository=repository,
                )
                release_first_ocr.set()
                first_outcome = first_future.result(timeout=10)
                duplicate_outcome = duplicate_future.result(timeout=10)

            self.assertFalse(first_outcome.reused_existing_record)
            self.assertTrue(duplicate_outcome.reused_existing_record)
            self.assertEqual(
                first_outcome.record.extraction_record_id,
                duplicate_outcome.record.extraction_record_id,
            )
            self.assertEqual(recognition_calls, 1)
            self.assertEqual(len(list(store.storage_directory.glob("*/*.json"))), 1)

    def test_failed_pipeline_keeps_source_intact_and_saves_no_extraction(self) -> None:
        content = image_bytes()
        upload = save_uploaded_source(
            "retryable.png",
            content,
            raw_directory=self.raw_directory,
        )
        with tempfile.TemporaryDirectory() as output_directory:
            store = ExtractionStore(Path(output_directory) / "extracted")

            def unavailable_ocr(_page: bytes) -> TimedOCRResult:
                raise OCRServiceConnectionError("Local OCR service unavailable.")

            service = DocumentProcessingService(
                store=store,
                ocr_recognizer=unavailable_ocr,
            )
            with patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""}):
                with self.assertRaises(PageOCRFailure):
                    process_uploaded_source(upload, processor=service)

            self.assertEqual(upload.path.read_bytes(), content)
            self.assertEqual(list(store.storage_directory.glob("*/*.json")), [])

    def test_processing_stops_if_stored_source_changed_after_validation(self) -> None:
        upload = save_uploaded_source(
            "inspection.png",
            image_bytes(),
            raw_directory=self.raw_directory,
        )
        upload.path.write_bytes(b"changed")

        class NeverCalledProcessor:
            def process_bytes(self, _filename: str, _content: bytes):
                raise AssertionError("processor should not be called for modified source")

        with self.assertRaisesRegex(UploadStorageError, "changed after upload"):
            process_uploaded_source(upload, processor=NeverCalledProcessor())


class UnifiedStreamlitTests(unittest.TestCase):
    def test_processing_waits_for_an_explicit_upload_action(self) -> None:
        with patch("app.processing_ui.save_uploaded_source") as save_source:
            app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run()

        self.assertFalse(app.exception)
        self.assertEqual(
            app.file_uploader[0].label,
            "1. Upload an inspection report",
        )
        self.assertTrue(app.button[0].disabled)
        save_source.assert_not_called()

    def test_unified_navigation_and_export_page_render(self) -> None:
        with patch("app.export_ui.ExportRepository") as export_repository:
            export_repository.return_value.list_document_ids.return_value = []
            app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run()
            self.assertFalse(app.exception)
            navigation = app.sidebar.radio[0]
            self.assertEqual(
                navigation.options,
                [
                    "Document Processing",
                    "Ground Truth Annotation",
                    "Human Review",
                    "Evaluation",
                    "Export",
                ],
            )
            self.assertEqual(
                app.header[0].value,
                "Document extraction and review",
            )

            navigation.set_value("Export").run()
            self.assertFalse(app.exception)
            self.assertTrue(
                any("No extraction, ground-truth" in item.value for item in app.info)
            )

    def test_annotation_route_does_not_render_predictions(self) -> None:
        with patch("app.annotation.ui.RawSourceRepository") as repository:
            repository.return_value.list_source_names.return_value = []
            app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run()
            app.session_state["ndtiq_upload_result"] = {
                "private_prediction": "never display in annotation"
            }
            app.sidebar.radio[0].set_value("Ground Truth Annotation").run()

        self.assertFalse(app.exception)
        self.assertNotIn("ndtiq_upload_result", app.session_state)
        rendered_text = " ".join(
            [item.value for item in app.markdown]
            + [item.value for item in app.caption]
            + [item.value for item in app.warning]
        )
        self.assertNotIn("Extracted value:", rendered_text)
        self.assertNotIn("OCR confidence:", rendered_text)
        self.assertNotIn("never display in annotation", rendered_text)

    def test_unified_review_and_evaluation_routes_use_existing_apps(self) -> None:
        cases = (
            (
                "Human Review",
                "app.review.ui.ExtractionRepository",
                ROOT / "app" / "streamlit_app.py",
                "NDTiQ — Extraction review",
            ),
            (
                "Evaluation",
                "app.evaluation.ui.ExtractionRepository",
                ROOT / "app" / "streamlit_app.py",
                "NDTiQ — Extraction evaluation",
            ),
            (
                "Human Review",
                "app.review.ui.ExtractionRepository",
                ROOT / "review_app.py",
                "NDTiQ — Extraction review",
            ),
            (
                "Evaluation",
                "app.evaluation.ui.ExtractionRepository",
                ROOT / "evaluation_app.py",
                "NDTiQ — Extraction evaluation",
            ),
        )
        for page, repository_path, entry_point, expected_title in cases:
            with self.subTest(page=page, entry_point=entry_point.name):
                with patch(repository_path) as repository:
                    repository.return_value.list_records.return_value = []
                    app = AppTest.from_file(str(entry_point)).run()
                    if entry_point.name == "streamlit_app.py":
                        app.sidebar.radio[0].set_value(page).run()

                self.assertFalse(app.exception)
                self.assertIn(expected_title, [item.value for item in app.title])


if __name__ == "__main__":
    unittest.main()
