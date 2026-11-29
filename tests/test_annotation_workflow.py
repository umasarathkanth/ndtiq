import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.annotation.sources import (
    REPORT_002_SHA256,
    RawSourceRepository,
    SourceDocumentError,
    document_id_for_digest,
)
from app.annotation.storage import (
    GroundTruthStore,
    RecordConflictError,
)
from app.validation.ground_truth import GroundTruthRecord
from app.validation.types import BoundingBox, SourceReference


ROOT = Path(__file__).resolve().parents[1]


def image_bytes(image_format: str) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), color=(235, 235, 235)).save(
        stream,
        format=image_format,
    )
    return stream.getvalue()


def synthetic_pdf_bytes() -> bytes:
    document = fitz.open()
    document.new_page(width=200, height=100).insert_text((20, 30), "Synthetic report")
    document.new_page(width=180, height=120).insert_text((20, 30), "Second page")
    content = document.tobytes()
    document.close()
    return content


class RawSourceRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.raw_directory = Path(self.temporary_directory.name) / "raw"
        self.raw_directory.mkdir()
        self.repository = RawSourceRepository(self.raw_directory)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_lists_and_loads_original_jpg_and_png(self) -> None:
        jpg = image_bytes("JPEG")
        png = image_bytes("PNG")
        (self.raw_directory / "inspection.jpg").write_bytes(jpg)
        (self.raw_directory / "inspection.png").write_bytes(png)
        (self.raw_directory / "notes.txt").write_text("not a report", encoding="utf-8")

        self.assertEqual(
            self.repository.list_source_names(),
            ["inspection.jpg", "inspection.png"],
        )
        for filename, original in (
            ("inspection.jpg", jpg),
            ("inspection.png", png),
        ):
            with self.subTest(filename=filename):
                source = self.repository.load(filename)
                self.assertEqual(source.pages[0].image_bytes, original)
                self.assertEqual(source.pages[0].page_number, 1)
                self.assertEqual(
                    (source.pages[0].width_px, source.pages[0].height_px),
                    (64, 48),
                )

    def test_renders_pdf_pages_in_memory_without_changing_original(self) -> None:
        original = synthetic_pdf_bytes()
        pdf_path = self.raw_directory / "two-pages.pdf"
        pdf_path.write_bytes(original)
        before_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

        source = self.repository.load(pdf_path.name)

        self.assertEqual([page.page_number for page in source.pages], [1, 2])
        self.assertTrue(all(page.image_bytes.startswith(b"\x89PNG\r\n\x1a\n") for page in source.pages))
        self.assertTrue(all(page.width_px > 0 and page.height_px > 0 for page in source.pages))
        self.assertEqual(hashlib.sha256(pdf_path.read_bytes()).hexdigest(), before_hash)
        self.assertEqual([path.name for path in self.raw_directory.iterdir()], ["two-pages.pdf"])

    def test_rejects_mismatched_and_unsupported_files(self) -> None:
        (self.raw_directory / "bad.jpg").write_bytes(b"%PDF-not-an-image")
        (self.raw_directory / "notes.txt").write_text("text", encoding="utf-8")

        with self.assertRaises(SourceDocumentError):
            self.repository.load("bad.jpg")
        with self.assertRaises(SourceDocumentError):
            self.repository.load("notes.txt")

    def test_document_ids_are_content_stable_and_preserve_report_002_identity(self) -> None:
        digest = hashlib.sha256(b"same source bytes").hexdigest()

        self.assertEqual(
            document_id_for_digest(digest),
            document_id_for_digest(digest),
        )
        self.assertEqual(
            document_id_for_digest(REPORT_002_SHA256),
            "report_002",
        )
        self.assertTrue(document_id_for_digest(digest).startswith("sha256_"))


class GroundTruthStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_directory = Path(self.temporary_directory.name) / "ground_truth"
        self.store = GroundTruthStore(self.storage_directory)
        self.dimensions = [
            {"page_number": 1, "width_px": 100, "height_px": 80}
        ]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def create_field(
        self,
        *,
        value: str | None,
        occurrence: int = 1,
        value_status: str = "present",
    ):
        return self.store.create_field(
            label_transcription="Inspection Date",
            field_key=None,
            ground_truth_value=value,
            value_status=value_status,
            occurrence=occurrence,
            source_ref=SourceReference(
                page_number=1,
                bounding_box=BoundingBox(x=10, y=12, width=30, height=8),
                note="upper-left report details",
            ),
        )

    def test_record_is_not_written_until_explicit_save_and_serializes_validly(self) -> None:
        field = self.create_field(value="2026-04-15")
        record = self.store.create_finalized_record(
            document_id="synthetic_document",
            page_dimensions=self.dimensions,
            fields=[field],
        )

        self.assertFalse(self.storage_directory.exists())
        output_path = self.store.save_finalized_record(record)

        self.assertEqual(
            output_path,
            self.storage_directory
            / "synthetic_document"
            / f"{record.ground_truth_record_id}.json",
        )
        loaded = GroundTruthRecord.model_validate_json(
            output_path.read_text(encoding="utf-8")
        )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded.fields[0].ground_truth_value, "2026-04-15")
        self.assertEqual(loaded.fields[0].source_refs[0].page_number, 1)
        self.assertIsNotNone(loaded.created_at)
        self.assertEqual(loaded.created_at.utcoffset().total_seconds(), 0)
        self.assertNotIn("extracted_value", payload["fields"][0])

    def test_multiple_fields_and_revisions_have_unique_ids(self) -> None:
        first_fields = [
            self.create_field(value="2026-04-15", occurrence=1),
            self.create_field(value="2026-04-16", occurrence=2),
        ]
        first = self.store.create_finalized_record(
            document_id="synthetic_document",
            page_dimensions=self.dimensions,
            fields=first_fields,
        )
        self.store.save_finalized_record(first)

        second = self.store.create_finalized_record(
            document_id="synthetic_document",
            page_dimensions=self.dimensions,
            fields=[self.create_field(value="2026-04-17")],
        )

        self.assertEqual(first.revision, 1)
        self.assertEqual(second.revision, 2)
        self.assertEqual(second.supersedes_ground_truth_record_id, first.ground_truth_record_id)
        self.assertNotEqual(first.ground_truth_record_id, second.ground_truth_record_id)
        self.assertEqual(
            len({field.ground_truth_field_id for field in first.fields}),
            2,
        )
        second_path = self.store.save_finalized_record(second)
        self.assertTrue(second_path.is_file())

    def test_existing_finalized_record_is_never_overwritten(self) -> None:
        record = self.store.create_finalized_record(
            document_id="synthetic_document",
            page_dimensions=self.dimensions,
            fields=[self.create_field(value="2026-04-15")],
        )
        output_path = self.store.save_finalized_record(record)
        original_bytes = output_path.read_bytes()

        with self.assertRaises(RecordConflictError):
            self.store.save_finalized_record(record)

        self.assertEqual(output_path.read_bytes(), original_bytes)

    def test_unsafe_record_id_is_rejected_without_writing_outside_document_directory(
        self,
    ) -> None:
        record = self.store.create_finalized_record(
            document_id="synthetic_document",
            page_dimensions=self.dimensions,
            fields=[self.create_field(value="2026-04-15")],
        )
        payload = record.model_dump()
        payload["ground_truth_record_id"] = "../../escaped"
        unsafe_record = GroundTruthRecord.model_validate(payload)

        with self.assertRaisesRegex(ValueError, "unsupported path characters"):
            self.store.save_finalized_record(unsafe_record)

        self.assertFalse(self.storage_directory.exists())
        self.assertFalse(Path(self.temporary_directory.name, "escaped.json").exists())

    def test_invalid_field_data_is_rejected_by_existing_contract(self) -> None:
        with self.assertRaises(ValidationError):
            self.create_field(value=None, value_status="present")

        with self.assertRaises(ValidationError):
            self.create_field(value=None, value_status="unknown")

    def test_record_with_out_of_bounds_source_location_is_rejected(self) -> None:
        field = self.store.create_field(
            label_transcription="Inspection Date",
            field_key=None,
            ground_truth_value="2026-04-15",
            value_status="present",
            occurrence=1,
            source_ref=SourceReference(
                page_number=1,
                bounding_box=BoundingBox(x=95, y=12, width=10, height=8),
            ),
        )

        with self.assertRaises(ValidationError):
            self.store.create_finalized_record(
                document_id="synthetic_document",
                page_dimensions=self.dimensions,
                fields=[field],
            )

    def test_annotation_imports_are_blinded_from_extraction_and_ocr_modules(self) -> None:
        code = (
            "import sys; "
            "import app.annotation.ui; "
            "from app.validation.ground_truth import GroundTruthRecord; "
            "forbidden = {'app.validation.extraction', 'app.extraction', "
            "'app.ocr.client'}; "
            "assert not (forbidden & set(sys.modules)); "
            "print('isolated')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "isolated")
        for path in (ROOT / "app" / "annotation").glob("*.py"):
            source = path.read_text(encoding="utf-8")
            for forbidden in (
                "data/extracted",
                "app.validation.extraction",
                "app.extraction",
                "app.ocr",
                "extracted_value",
                "ocr_snapshot",
            ):
                self.assertNotIn(forbidden, source)


class AnnotationUILayoutTests(unittest.TestCase):
    def test_preview_and_form_render_in_panes_without_saving_a_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_directory = root / "raw"
            raw_directory.mkdir()
            (raw_directory / "inspection.pdf").write_bytes(synthetic_pdf_bytes())
            repository = RawSourceRepository(raw_directory)
            storage_directory = root / "ground_truth"
            store = GroundTruthStore(storage_directory)

            with (
                patch("app.annotation.ui.RawSourceRepository", return_value=repository),
                patch("app.annotation.ui.GroundTruthStore", return_value=store),
            ):
                app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
                app.button[0].click().run()

            self.assertFalse(app.exception)
            self.assertGreaterEqual(len(app.columns), 2)
            self.assertEqual(app.columns[0].subheader[0].value, "Source document")
            self.assertEqual(app.columns[1].subheader[0].value, "Transcribe fields")
            self.assertEqual(app.slider[0].label, "Preview zoom")
            self.assertEqual(app.slider[0].value, 100)
            self.assertIn("Label transcription", [item.label for item in app.text_input])
            self.assertIn("Ground-truth value", [item.label for item in app.text_area])
            self.assertEqual(
                app.selectbox[1].options,
                ["Page 1 of 2", "Page 2 of 2"],
            )
            self.assertIn("Current page: 1 of 2", [item.value for item in app.caption])
            self.assertFalse(storage_directory.exists())


if __name__ == "__main__":
    unittest.main()
