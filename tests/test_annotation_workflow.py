import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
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


@contextmanager
def annotation_test_app():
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
            yield app, store, repository, storage_directory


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
    @staticmethod
    def _add_field(app: AppTest) -> None:
        next(
            button
            for button in app.button
            if button.label == "Add another field"
        ).click().run()

    def test_normal_form_hides_status_and_keeps_source_optional(self) -> None:
        with annotation_test_app() as (app, _, _, storage_directory):
            self.assertFalse(app.exception)
            self.assertGreaterEqual(len(app.columns), 2)
            self.assertEqual(app.columns[0].subheader[0].value, "1. Original report")
            self.assertEqual(
                app.columns[1].subheader[0].value,
                "2. Ground-truth fields",
            )
            self.assertIn(
                "Select the preview to open the page at full size.",
                [item.value for item in app.caption],
            )
            self.assertEqual(app.selectbox[0].label, "Original report")
            self.assertEqual(
                app.selectbox[1].options,
                ["Page 1 of 2", "Page 2 of 2"],
            )
            self._add_field(app)

            self.assertNotIn("Value status", [item.label for item in app.selectbox])
            self.assertNotIn(
                "Page where this information appears",
                [item.label for item in app.selectbox],
            )
            checkboxes = {item.label: item for item in app.checkbox}
            self.assertFalse(checkboxes["Value needs special handling?"].value)
            self.assertFalse(checkboxes["Add source reference (optional)"].value)
            self.assertFalse(checkboxes["This label appears more than once"].value)
            self.assertNotIn(
                "Occurrence (required for repeated labels)",
                [item.label for item in app.number_input],
            )
            self.assertIn(
                "Ground-truth value (required)",
                [item.label for item in app.text_area],
            )
            self.assertTrue(
                any(
                    "These example values are not prefilled ground truth."
                    in item.value
                    for item in app.caption
                )
            )
            self.assertNotIn(
                "Ground-truth field ID",
                [item.value for item in app.caption],
            )
            input_labels = [item.label for item in app.text_input]
            self.assertNotIn("Optional annotator-defined field key", input_labels)
            self.assertNotIn("document_id", input_labels)
            self.assertFalse(storage_directory.exists())

    def test_special_handling_selector_preserves_existing_statuses(self) -> None:
        with annotation_test_app() as (app, _, _, storage_directory):
            self._add_field(app)
            special_handling = next(
                item
                for item in app.checkbox
                if item.label == "Value needs special handling?"
            )
            special_handling.set_value(True).run()

            status_selector = next(
                item for item in app.selectbox if item.label == "Value status"
            )
            self.assertEqual(
                status_selector.options,
                [
                    "Present and readable",
                    "Present but unreadable",
                    "Not present in the report",
                    "Not applicable",
                ],
            )
            self.assertFalse(storage_directory.exists())

    def test_normal_value_is_saved_as_present_without_status_selection(self) -> None:
        with annotation_test_app() as (app, store, repository, storage_directory):
            self._add_field(app)
            next(
                item for item in app.text_input if item.label == "Field label (required)"
            ).set_value("Date of Examination").run()
            next(
                item for item in app.text_area if item.label == "Ground-truth value (required)"
            ).set_value("27.07.2025").run()
            self.assertNotIn("Value status", [item.label for item in app.selectbox])

            next(
                button for button in app.button if button.label == "Finalize and save"
            ).click().run()

            document_id = repository.load("inspection.pdf").document_id
            records = store.records_for_document(document_id)
            self.assertFalse(app.exception)
            self.assertEqual(len(records), 1)
            field = records[0].fields[0]
            self.assertEqual(field.label_transcription, "Date of Examination")
            self.assertEqual(field.ground_truth_value, "27.07.2025")
            self.assertEqual(field.value_status, "present")
            self.assertEqual(field.source_refs, [])
            self.assertTrue(storage_directory.is_dir())

    def test_missing_and_unreadable_values_can_be_finalized_empty(self) -> None:
        with annotation_test_app() as (app, store, repository, _):
            self._add_field(app)
            next(
                item for item in app.text_input if item.label == "Field label (required)"
            ).set_value("Inspection Result").run()
            next(
                item
                for item in app.checkbox
                if item.label == "Value needs special handling?"
            ).set_value(True).run()
            next(
                item for item in app.selectbox if item.label == "Value status"
            ).set_value("not_present").run()
            self.assertNotIn(
                "Ground-truth value (required)",
                [item.label for item in app.text_area],
            )

            self._add_field(app)
            labels = [
                item for item in app.text_input if item.label == "Field label (required)"
            ]
            labels[1].set_value("Indication").run()
            special_controls = [
                item
                for item in app.checkbox
                if item.label == "Value needs special handling?"
            ]
            special_controls[-1].set_value(True).run()
            status_selectors = [
                item for item in app.selectbox if item.label == "Value status"
            ]
            status_selectors[-1].set_value("illegible").run()

            next(
                button for button in app.button if button.label == "Finalize and save"
            ).click().run()

            document_id = repository.load("inspection.pdf").document_id
            fields = store.records_for_document(document_id)[0].fields
            self.assertFalse(app.exception)
            self.assertEqual(
                [(field.value_status, field.ground_truth_value) for field in fields],
                [("not_present", None), ("illegible", None)],
            )

    def test_empty_present_value_cannot_be_finalized(self) -> None:
        with annotation_test_app() as (app, _, _, storage_directory):
            self._add_field(app)
            next(
                item for item in app.text_input if item.label == "Field label (required)"
            ).set_value("Material").run()
            next(
                button for button in app.button if button.label == "Finalize and save"
            ).click().run()

            self.assertFalse(app.exception)
            self.assertTrue(
                any(
                    "A Present field needs a ground-truth value" in item.value
                    for item in app.error
                )
            )
            self.assertFalse(storage_directory.exists())

    def test_switching_special_status_to_present_requires_a_value(self) -> None:
        with annotation_test_app() as (app, _, _, storage_directory):
            self._add_field(app)
            next(
                item for item in app.text_input if item.label == "Field label (required)"
            ).set_value("Inspection Date").run()
            next(
                item
                for item in app.checkbox
                if item.label == "Value needs special handling?"
            ).set_value(True).run()
            selector = next(
                item for item in app.selectbox if item.label == "Value status"
            )
            selector.set_value("not_present").run()
            selector = next(
                item for item in app.selectbox if item.label == "Value status"
            )
            selector.set_value("present").run()

            value_input = next(
                item for item in app.text_area if item.label == "Ground-truth value (required)"
            )
            self.assertEqual(value_input.value, "")
            next(
                button for button in app.button if button.label == "Finalize and save"
            ).click().run()

            self.assertTrue(
                any(
                    "A Present field needs a ground-truth value" in item.value
                    for item in app.error
                )
            )
            self.assertFalse(storage_directory.exists())

    def test_fields_can_be_added_edited_and_removed_without_saving(self) -> None:
        with annotation_test_app() as (app, _, _, storage_directory):
            self._add_field(app)
            next(
                item for item in app.text_input if item.label == "Field label (required)"
            ).set_value("Date of Examination").run()
            next(
                item for item in app.text_area if item.label == "Ground-truth value (required)"
            ).set_value("27.07.2025").run()
            next(
                item for item in app.text_area if item.label == "Ground-truth value (required)"
            ).set_value("28.07.2025").run()

            self._add_field(app)
            field_labels = [
                item for item in app.text_input if item.label == "Field label (required)"
            ]
            self.assertEqual(len(field_labels), 2)
            field_labels[1].set_value("Inspection Result").run()

            remove_buttons = [
                button for button in app.button if button.label == "Remove field"
            ]
            self.assertEqual(len(remove_buttons), 2)
            remove_buttons[-1].click().run()

            remaining_labels = [
                item
                for item in app.text_input
                if item.label == "Field label (required)"
            ]
            remaining_values = [
                item
                for item in app.text_area
                if item.label == "Ground-truth value (required)"
            ]
            self.assertFalse(app.exception)
            self.assertEqual(len(remaining_labels), 1)
            self.assertEqual(remaining_labels[0].value, "Date of Examination")
            self.assertEqual(remaining_values[0].value, "28.07.2025")
            self.assertFalse(storage_directory.exists())


if __name__ == "__main__":
    unittest.main()
