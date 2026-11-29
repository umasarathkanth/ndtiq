import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pymupdf as fitz
from PIL import Image
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.annotation.sources import RawSourceRepository
from app.review.extractions import (
    ExtractionRepository,
    ExtractionRepositoryError,
)
from app.review.storage import (
    ReviewStorageError,
    ReviewStore,
    ReviewWriteConflictError,
)
from app.review.workflow import ReviewWorkflow
from app.validation.extraction import ExtractionRecord
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import ReviewAction
from test_data_contracts import valid_extraction_record

ROOT = Path(__file__).resolve().parents[1]


def image_bytes() -> bytes:
    import io

    stream = io.BytesIO()
    Image.new("RGB", (64, 48), color=(235, 235, 235)).save(stream, format="PNG")
    return stream.getvalue()


def synthetic_pdf_bytes() -> bytes:
    document = fitz.open()
    document.new_page(width=200, height=100).insert_text((20, 30), "Synthetic review")
    document.new_page(width=180, height=120).insert_text((20, 30), "Second page")
    content = document.tobytes()
    document.close()
    return content


def extraction_payload(source_filename: str = "inspection.png") -> dict:
    payload = valid_extraction_record()
    payload["document_metadata"]["source_filename"] = source_filename
    return payload


def prepare_synthetic_project(root: Path):
    raw_directory = root / "raw"
    extraction_directory = root / "extracted"
    raw_directory.mkdir()
    content = image_bytes()
    (raw_directory / "inspection.png").write_bytes(content)
    document_id = f"sha256_{hashlib.sha256(content).hexdigest()}"

    payload = extraction_payload()
    payload["document_id"] = document_id
    payload["document_metadata"]["document_id"] = document_id
    extraction_record = ExtractionRecord.model_validate(payload)
    record_directory = extraction_directory / document_id
    record_directory.mkdir(parents=True)
    extraction_path = record_directory / f"{extraction_record.extraction_record_id}.json"
    extraction_path.write_text(json.dumps(payload), encoding="utf-8")

    return (
        raw_directory,
        extraction_directory,
        extraction_path,
        extraction_record,
    )


def make_event(
    *,
    action: ReviewAction = ReviewAction.APPROVED,
    event_id: str | None = None,
    field_id: str = "test_field_001",
    reviewer_value: str | None = None,
    reason: str | None = None,
) -> ReviewEvent:
    return ReviewEvent(
        event_id=event_id or f"evt_{uuid4().hex}",
        occurred_at=datetime.now(timezone.utc),
        actor_id="reviewer-001",
        field_id=field_id,
        action=action,
        reviewer_value=reviewer_value,
        reason=reason,
        active_duration_ms=250,
    )


class ExtractionRepositoryTests(unittest.TestCase):
    def test_lists_nested_and_legacy_flat_extraction_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "extracted"
            root.mkdir()
            nested_payload = extraction_payload()
            nested_payload["document_id"] = "nested_document"
            nested_payload["document_metadata"]["document_id"] = "nested_document"
            nested = root / "nested_document"
            nested.mkdir()
            (nested / "test_extraction_001.json").write_text(
                json.dumps(nested_payload),
                encoding="utf-8",
            )

            flat_payload = extraction_payload()
            flat_payload["document_id"] = "flat_document"
            flat_payload["document_metadata"]["document_id"] = "flat_document"
            (root / "flat_document.json").write_text(
                json.dumps(flat_payload),
                encoding="utf-8",
            )

            records = ExtractionRepository(root).list_records()

            self.assertEqual(len(records), 2)
            self.assertEqual(
                {artifact.record.document_id for artifact in records},
                {"nested_document", "flat_document"},
            )

    def test_rejects_artifacts_that_do_not_match_their_document_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "extracted"
            wrong_directory = root / "wrong_document"
            wrong_directory.mkdir(parents=True)
            (wrong_directory / "test_extraction_001.json").write_text(
                json.dumps(extraction_payload()),
                encoding="utf-8",
            )

            with self.assertRaises(ExtractionRepositoryError):
                ExtractionRepository(root).list_records()


class ReviewWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        (
            self.raw_directory,
            self.extraction_directory,
            self.extraction_path,
            self.extraction,
        ) = prepare_synthetic_project(self.root)
        self.extraction_bytes = self.extraction_path.read_bytes()
        self.review_directory = self.root / "reviews"
        self.store = ReviewStore(self.review_directory)
        self.workflow = ReviewWorkflow(self.store)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_each_supported_action_is_appended_with_identity_and_active_time(self) -> None:
        cases = [
            (ReviewAction.APPROVED, None, None),
            (ReviewAction.CORRECTED, "corrected value", "Correction reason"),
            (ReviewAction.REJECTED, None, "Value does not belong to this field"),
            (ReviewAction.FLAGGED, None, "Needs specialist inspection"),
            (ReviewAction.MANUALLY_TRANSCRIBED, "manual value", None),
        ]

        for action, reviewer_value, reason in cases:
            with self.subTest(action=action.value):
                record = self.workflow.record_field_action(
                    extraction=self.extraction,
                    field_id="test_field_001",
                    actor_id="reviewer-001",
                    action=action,
                    reviewer_value=reviewer_value,
                    reason=reason,
                    active_duration_ms=250,
                )
                self.assertEqual(record.events[-1].action, action)
                self.assertEqual(record.events[-1].actor_id, "reviewer-001")
                self.assertEqual(record.events[-1].active_duration_ms, 250)

        record = self.store.get_for_extraction(
            self.extraction.document_id,
            self.extraction.extraction_record_id,
        )
        self.assertIsNotNone(record)
        self.assertEqual([event.action for event in record.events], [item[0] for item in cases])
        self.assertEqual(len({event.event_id for event in record.events}), len(cases))
        self.assertEqual(self.extraction_path.read_bytes(), self.extraction_bytes)

    def test_missed_field_is_manually_transcribed_and_identified_in_event(self) -> None:
        record = self.workflow.record_missed_field(
            extraction=self.extraction,
            actor_id="reviewer-001",
            label="Inspector",
            reviewer_value="J. Smith",
            source_page_number=1,
            source_location="signature block at lower right",
            reason="Not detected as a candidate",
            active_duration_ms=1400,
        )

        event = record.events[0]
        self.assertEqual(event.action, ReviewAction.MANUALLY_TRANSCRIBED)
        self.assertTrue(event.field_id.startswith("missed_"))
        self.assertEqual(event.reviewer_value, "J. Smith")
        self.assertIn("Inspector", event.reason)
        self.assertIn("source page: 1", event.reason)
        self.assertIn("lower right", event.reason)
        self.assertEqual(event.active_duration_ms, 1400)

    def test_appending_preserves_history_and_never_changes_extraction_json(self) -> None:
        first = make_event(action=ReviewAction.APPROVED)
        second = make_event(
            action=ReviewAction.CORRECTED,
            reviewer_value="corrected value",
        )
        first_record = self.store.append_event(
            document_id=self.extraction.document_id,
            extraction_record_id=self.extraction.extraction_record_id,
            event=first,
        )
        second_record = self.store.append_event(
            document_id=self.extraction.document_id,
            extraction_record_id=self.extraction.extraction_record_id,
            event=second,
        )

        self.assertEqual(len(first_record.events), 1)
        self.assertEqual(len(second_record.events), 2)
        self.assertEqual(second_record.events, [first, second])
        self.assertEqual(self.extraction_path.read_bytes(), self.extraction_bytes)
        saved_path = next(self.review_directory.rglob("*.json"))
        loaded = ReviewRecord.model_validate_json(saved_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded.events, [first, second])

    def test_existing_event_id_conflict_does_not_change_review_history(self) -> None:
        event = make_event()
        record = self.store.append_event(
            document_id=self.extraction.document_id,
            extraction_record_id=self.extraction.extraction_record_id,
            event=event,
        )
        path = next(self.review_directory.rglob("*.json"))
        before = path.read_bytes()

        with self.assertRaises(ReviewWriteConflictError):
            self.store.append_event(
                document_id=self.extraction.document_id,
                extraction_record_id=self.extraction.extraction_record_id,
                event=event,
            )

        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(record.events), 1)

    def test_conflicting_writer_fails_without_creating_a_record(self) -> None:
        with self.store._write_lock(self.extraction.document_id):
            with self.assertRaises(ReviewWriteConflictError):
                self.store.append_event(
                    document_id=self.extraction.document_id,
                    extraction_record_id=self.extraction.extraction_record_id,
                    event=make_event(),
                )

        self.assertIsNone(
            self.store.get_for_extraction(
                self.extraction.document_id,
                self.extraction.extraction_record_id,
            )
        )
        self.assertEqual(list(self.review_directory.rglob("*.json")), [])

    def test_invalid_events_and_unsafe_document_or_record_ids_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            make_event(action="invalid-action")
        with self.assertRaises(ValidationError):
            make_event(action=ReviewAction.CORRECTED)

        with self.assertRaises(ValueError):
            self.store.get_for_extraction("../outside", "test_extraction_001")

        malformed_directory = self.review_directory / self.extraction.document_id
        malformed_directory.mkdir(parents=True)
        malformed_record = ReviewRecord(
            schema_version="1.0.0",
            record_type="review",
            document_id=self.extraction.document_id,
            review_record_id="safe_filename",
            extraction_record_id=self.extraction.extraction_record_id,
            created_at=datetime.now(timezone.utc),
            events=[],
        ).model_dump(mode="json")
        malformed_record["review_record_id"] = "../outside"
        (malformed_directory / "safe_filename.json").write_text(
            json.dumps(malformed_record),
            encoding="utf-8",
        )

        with self.assertRaises(ReviewStorageError):
            self.store.get_for_extraction(
                self.extraction.document_id,
                self.extraction.extraction_record_id,
            )

    def test_no_review_record_exists_until_an_event_is_appended(self) -> None:
        self.assertIsNone(
            self.store.get_for_extraction(
                self.extraction.document_id,
                self.extraction.extraction_record_id,
            )
        )
        self.assertFalse(self.review_directory.exists())

    def test_review_and_raw_data_are_git_ignored(self) -> None:
        result = subprocess.run(
            [
                "git",
                "check-ignore",
                "--no-index",
                "--",
                "data/raw/report_001.jpg",
                "data/reviews/synthetic_document/review.json",
                "data/evaluations/synthetic_document/evaluation.json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


class ReviewUITests(unittest.TestCase):
    def test_ui_is_blinded_and_does_not_write_before_a_review_action(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (
                raw_directory,
                extraction_directory,
                _,
                extraction,
            ) = prepare_synthetic_project(root)
            repository = ExtractionRepository(extraction_directory)
            sources = RawSourceRepository(raw_directory)
            review_directory = root / "reviews"
            store = ReviewStore(review_directory)

            with (
                patch("app.review.ui.ExtractionRepository", return_value=repository),
                patch("app.review.ui.RawSourceRepository", return_value=sources),
                patch("app.review.ui.ReviewStore", return_value=store),
            ):
                app = AppTest.from_file(str(ROOT / "review_app.py")).run()

            self.assertFalse(app.exception)
            self.assertTrue(
                any("Reviewer identity" in item.label for item in app.text_input)
            )
            self.assertTrue(
                any("Missed field value" in item.label for item in app.text_area)
            )
            self.assertTrue(
                any("OCR confidence" in item.value for item in app.caption)
            )
            self.assertFalse(review_directory.exists())
            self.assertEqual(extraction.extraction_record_id, "test_extraction_001")

    def test_review_ui_does_not_import_ground_truth_or_ocr_pipeline(self) -> None:
        code = (
            "import sys; "
            "import app.review.ui; "
            "forbidden = {'app.validation.ground_truth', 'app.annotation.storage', "
            "'app.ocr.client', 'app.extraction'}; "
            "assert not (forbidden & set(sys.modules)); "
            "print('isolated')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "isolated")


class ReviewSourceViewerTests(unittest.TestCase):
    def test_pdf_source_is_rendered_page_by_page_without_modification(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_directory = Path(temporary_directory) / "raw"
            raw_directory.mkdir()
            pdf_path = raw_directory / "source.pdf"
            original = synthetic_pdf_bytes()
            pdf_path.write_bytes(original)
            source = RawSourceRepository(raw_directory).load(pdf_path.name)

            self.assertEqual([page.page_number for page in source.pages], [1, 2])
            self.assertEqual(pdf_path.read_bytes(), original)
            self.assertTrue(all(page.image_bytes.startswith(b"\x89PNG") for page in source.pages))


if __name__ == "__main__":
    unittest.main()
