import csv
import hashlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.annotation.storage import GroundTruthStore
from app.evaluation.storage import EvaluationStore
from app.exports import (
    CSV_COLUMNS,
    ExportError,
    ExportArtifact,
    ExportRepository,
    build_extraction_csv_download,
    build_json_download,
)
from app.review.extractions import ExtractionRepository
from app.review.storage import ReviewStore
from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord
from app.validation.review import ReviewRecord
from test_data_contracts import valid_extraction_record, valid_ground_truth_record

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_UTC = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)


def extraction_payload(
    *,
    record_id: str = "test_extraction_001",
    extracted_value: str | None = "A-001",
) -> dict:
    payload = valid_extraction_record()
    payload["extraction_record_id"] = record_id
    payload["created_at"] = SYNTHETIC_UTC.isoformat()
    payload["sections"][0]["fields"][0]["extracted_value"] = extracted_value
    return payload


def ground_truth_payload() -> dict:
    payload = valid_ground_truth_record()
    payload["created_at"] = SYNTHETIC_UTC.isoformat()
    payload["annotation_status"] = "completed"
    payload["provenance"]["completed_at"] = SYNTHETIC_UTC.isoformat()
    field = payload["fields"][0]
    field.update(
        {
            "label_transcription": "Report No",
            "field_key": "report_number",
            "ground_truth_value": "A-001",
            "value_status": "present",
            "source_refs": [{"page_number": 1, "bounding_box": None, "note": None}],
        }
    )
    return payload


def review_payload() -> dict:
    return {
        "schema_version": "1.0.0",
        "record_type": "review",
        "document_id": "test_document",
        "review_record_id": "test_review_001",
        "extraction_record_id": "test_extraction_001",
        "created_at": SYNTHETIC_UTC.isoformat(),
        "events": [
            {
                "event_id": "test_event_001",
                "occurred_at": SYNTHETIC_UTC.isoformat(),
                "actor_id": "reviewer-1",
                "field_id": "test_field_001",
                "action": "corrected",
                "reviewer_value": "human correction",
                "reason": "Synthetic test correction",
                "active_duration_ms": 100,
                "supersedes_event_id": None,
            }
        ],
    }


def evaluation_payload() -> dict:
    return {
        "schema_version": "1.1.0",
        "record_type": "evaluation",
        "document_id": "test_document",
        "evaluation_record_id": "test_evaluation_001",
        "extraction_record_id": "test_extraction_001",
        "ground_truth_record_id": "test_gt_001",
        "created_at": SYNTHETIC_UTC.isoformat(),
        "status": "complete",
        "field_alignments": [
            {
                "alignment_status": "matched",
                "extraction_field_id": "test_field_001",
                "ground_truth_field_id": "test_gt_field_001",
                "exact_string_correctness": True,
                "field_specific_normalized_correctness": True,
                "predicted_review_required": False,
                "ground_truth_review_required": False,
                "flagging_outcome": "true_negative",
                "normalization_method": "identity_exact",
            }
        ],
        "table_statuses": [],
        "total_processing_duration_ms": 20,
        "processing_time_per_page_ms": 20.0,
        "human_review_active_duration_ms": 0,
        "metrics": {
            "eligible_field_count": 1,
            "exact_string_accuracy": 1.0,
            "field_specific_normalized_accuracy": 1.0,
            "missed_ground_truth_fields": 0,
            "unmatched_predictions": 0,
            "wrong_field_flag_rate": 0.0,
            "false_positive_flag_rate": 0.0,
        },
        "metric_unavailability_reasons": {},
    }


class ExportWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.extraction_directory = self.root / "extracted"
        self.ground_truth_directory = self.root / "ground_truth"
        self.review_directory = self.root / "reviews"
        self.evaluation_directory = self.root / "evaluations"
        self.repository = ExportRepository(
            extraction_repository=ExtractionRepository(self.extraction_directory),
            ground_truth_store=GroundTruthStore(self.ground_truth_directory),
            review_store=ReviewStore(self.review_directory),
            evaluation_store=EvaluationStore(self.evaluation_directory),
        )
        self.paths = {
            "extraction": self._write(
                self.extraction_directory,
                "test_extraction_001",
                extraction_payload(),
                ExtractionRecord,
            ),
            "ground_truth": self._write(
                self.ground_truth_directory,
                "test_gt_001",
                ground_truth_payload(),
                GroundTruthRecord,
            ),
            "review": self._write(
                self.review_directory,
                "test_review_001",
                review_payload(),
                ReviewRecord,
            ),
            "evaluation": self._write(
                self.evaluation_directory,
                "test_evaluation_001",
                evaluation_payload(),
                EvaluationRecord,
            ),
        }

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write(self, root: Path, record_id: str, payload: dict, model_type) -> Path:
        model_type.model_validate(payload)
        directory = root / payload["document_id"]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{record_id}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def test_json_exports_all_four_types_with_complete_payloads(self) -> None:
        expected = {
            "extraction": ExtractionRecord,
            "ground_truth": GroundTruthRecord,
            "review": ReviewRecord,
            "evaluation": EvaluationRecord,
        }
        for record_type, model_type in expected.items():
            with self.subTest(record_type=record_type):
                artifact = self.repository.list_records(
                    "test_document",
                    record_type,
                )[0]
                before = self.paths[record_type].read_bytes()
                download = build_json_download(artifact)
                exported = json.loads(download.data.decode("utf-8"))
                stored = json.loads(before.decode("utf-8"))

                self.assertEqual(exported, stored)
                self.assertIsNotNone(model_type.model_validate(exported))
                self.assertEqual(download.mime_type, "application/json")
                self.assertTrue(download.filename.endswith(".json"))
                self.assertNotIn("/", download.filename)
                self.assertNotIn("\\", download.filename)
                self.assertIn(artifact.document_id, download.filename)
                self.assertIn(artifact.record_id, download.filename)
                self.assertEqual(self.paths[record_type].read_bytes(), before)

    def test_json_selects_one_exact_extraction_revision(self) -> None:
        second_path = self._write(
            self.extraction_directory,
            "test_extraction_002",
            extraction_payload(
                record_id="test_extraction_002",
                extracted_value="second revision",
            ),
            ExtractionRecord,
        )
        artifacts = self.repository.list_records("test_document", "extraction")
        selected = next(
            artifact
            for artifact in artifacts
            if artifact.record_id == "test_extraction_002"
        )

        exported = json.loads(build_json_download(selected).data.decode("utf-8"))

        self.assertEqual(exported["extraction_record_id"], "test_extraction_002")
        self.assertEqual(
            exported["sections"][0]["fields"][0]["extracted_value"],
            "second revision",
        )
        self.assertEqual(
            json.loads(second_path.read_text(encoding="utf-8")),
            exported,
        )
        self.assertEqual(len(artifacts), 2)

    def test_csv_quotes_unicode_multiline_and_keeps_extraction_values(self) -> None:
        payload = extraction_payload()
        field = payload["sections"][0]["fields"][0]
        field.update(
            {
                "label_ocr": 'UT, "quoted"\nラベル',
                "normalized_label": None,
                "raw_value_ocr": 'raw, "OCR"\nline 二',
                "extracted_value": 'candidate, "value"\n東京',
                "ocr_confidence": None,
                "confidence_flag": "unavailable",
                "extraction_confidence": None,
            }
        )
        second_field = {
            **field,
            "field_id": "test_field_002",
            "label_ocr": "Result",
            "normalized_label": "result",
            "raw_value_ocr": "Accept",
            "extracted_value": "Accept",
            "ocr_confidence": 75.0,
            "confidence_flag": "normal",
            "source_word_indices": [],
        }
        payload["sections"][0]["fields"].append(second_field)
        self.paths["extraction"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        artifact = self.repository.list_records("test_document", "extraction")[0]
        before = self.paths["extraction"].read_bytes()

        download = build_extraction_csv_download(artifact)
        decoded = download.data.decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(decoded, newline="")))

        self.assertEqual(download.mime_type, "text/csv")
        self.assertEqual(download.filename.rsplit(".", 1)[-1], "csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(tuple(rows[0].keys()), CSV_COLUMNS)
        self.assertEqual(rows[0]["label_ocr"], field["label_ocr"])
        self.assertEqual(rows[0]["raw_value_ocr"], field["raw_value_ocr"])
        self.assertEqual(rows[0]["extracted_value"], field["extracted_value"])
        self.assertEqual(rows[0]["normalized_label"], "")
        self.assertEqual(rows[0]["ocr_confidence"], "")
        self.assertEqual(rows[0]["extraction_confidence"], "")
        self.assertEqual(
            json.loads(rows[0]["source_word_indices_json"]),
            field["source_word_indices"],
        )
        self.assertNotEqual(
            rows[0]["extracted_value"],
            "human correction",
        )
        self.assertEqual(rows[1]["field_id"], "test_field_002")
        self.assertEqual(
            json.loads(rows[1]["source_word_indices_json"]),
            [],
        )
        self.assertEqual(self.paths["extraction"].read_bytes(), before)

    def test_csv_empty_sections_and_records_produce_header_only(self) -> None:
        for sections in (
            [{"section_name": "Empty section", "fields": []}],
            [],
        ):
            with self.subTest(section_count=len(sections)):
                payload = extraction_payload()
                payload["sections"] = sections
                self.paths["extraction"].write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                artifact = self.repository.list_records(
                    "test_document",
                    "extraction",
                )[0]

                text = build_extraction_csv_download(artifact).data.decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(text, newline=""))

                self.assertEqual(tuple(reader.fieldnames or ()), CSV_COLUMNS)
                self.assertEqual(list(reader), [])

    def test_csv_is_restricted_to_extraction_records(self) -> None:
        artifact = self.repository.list_records("test_document", "review")[0]

        with self.assertRaises(ExportError):
            build_extraction_csv_download(artifact)

    def test_invalid_records_are_rejected_before_export(self) -> None:
        payload = extraction_payload()
        payload["unexpected"] = "invalid"
        self.paths["extraction"].write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

        with self.assertRaises(ExportError):
            self.repository.list_records("test_document", "extraction")

    def test_record_changed_after_selection_is_revalidated(self) -> None:
        artifact = self.repository.list_records("test_document", "extraction")[0]
        payload = extraction_payload()
        payload["unexpected"] = True
        self.paths["extraction"].write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaises(ExportError):
            build_json_download(artifact)

    def test_missing_source_file_is_reported_without_creating_an_export(self) -> None:
        artifact = self.repository.list_records("test_document", "extraction")[0]
        artifact.path.unlink()

        with self.assertRaises(ExportError):
            build_json_download(artifact)

    def test_download_filename_encodes_unsafe_identifier_characters(self) -> None:
        payload = extraction_payload(record_id="../unsafe")
        payload["document_id"] = "../document"
        payload["document_metadata"]["document_id"] = "../document"
        record = ExtractionRecord.model_validate(payload)
        path = self.root / "unsafe-ids.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        artifact = ExportArtifact(
            record_type="extraction",
            document_id=record.document_id,
            record_id=record.extraction_record_id,
            path=path,
            record=record,
        )

        filename = build_json_download(artifact).filename

        self.assertNotIn("/", filename)
        self.assertNotIn("\\", filename)
        self.assertIn("%2E%2E%2Fdocument", filename)
        self.assertIn("%2E%2E%2Funsafe", filename)

    def test_listing_combines_documents_across_record_types(self) -> None:
        payload = ground_truth_payload()
        payload["document_id"] = "other_document"
        payload["ground_truth_record_id"] = "other_gt"
        payload["fields"] = []
        self._write(
            self.ground_truth_directory,
            "other_gt",
            payload,
            GroundTruthRecord,
        )

        self.assertEqual(
            self.repository.list_document_ids(),
            ["other_document", "test_document"],
        )

    def test_exporting_any_format_does_not_modify_source_files(self) -> None:
        before = {
            record_type: hashlib.sha256(path.read_bytes()).hexdigest()
            for record_type, path in self.paths.items()
        }
        for record_type in ("extraction", "ground_truth", "review", "evaluation"):
            artifact = self.repository.list_records(
                "test_document",
                record_type,
            )[0]
            build_json_download(artifact)
            if record_type == "extraction":
                build_extraction_csv_download(artifact)
        after = {
            record_type: hashlib.sha256(path.read_bytes()).hexdigest()
            for record_type, path in self.paths.items()
        }

        self.assertEqual(after, before)

    def test_unified_export_page_renders_download_for_exact_record(self) -> None:
        with patch("app.export_ui.ExportRepository", return_value=self.repository):
            app = AppTest.from_file(
                str(ROOT / "app" / "streamlit_app.py")
            ).run()
            app.sidebar.radio[0].set_value("Export").run()

        self.assertFalse(app.exception)
        self.assertEqual(app.header[0].value, "Export")
        displayed = " ".join(
            element.value
            for element in app.get("markdown")
            if isinstance(element.value, str)
        )
        self.assertIn("test_document", displayed)
        self.assertIn("test_extraction_001", displayed)
        self.assertTrue(
            any(
                button.label == "Download selected record"
                for button in app.get("download_button")
            )
        )


if __name__ == "__main__":
    unittest.main()
