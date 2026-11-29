import copy
import json
import math
import unittest
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from app.validation.evaluation import EvaluationRecord, FieldAlignment
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord
from app.validation.review import ReviewEvent, ReviewRecord
from app.validation.types import ReviewAction


ROOT = Path(__file__).resolve().parents[1]


def valid_extraction_record() -> dict:
    return {
        "schema_version": "1.0.0",
        "record_type": "extraction",
        "document_id": "test_document",
        "extraction_record_id": "test_extraction_001",
        "created_at": None,
        "document_metadata": {
            "document_id": "test_document",
            "source_filename": "test.png",
            "document_type": {
                "raw_ocr": "UT REPORT",
                "interpretation": "ultrasonic report",
                "review_status": "needs_human_review",
            },
            "page_count": 1,
            "source_image_dimensions_px": {"width": 100, "height": 100},
        },
        "page_dimensions": [
            {"page_number": 1, "width_px": 100, "height_px": 100}
        ],
        "processing": {
            "preprocessing_duration_ms": None,
            "ocr_duration_ms": None,
            "extraction_duration_ms": None,
            "validation_duration_ms": None,
            "total_processing_duration_ms": None,
            "ocr_engine_version": None,
        },
        "sections": [
            {
                "section_name": "Report details",
                "fields": [
                    {
                        "field_id": "test_field_001",
                        "label_ocr": "Report No",
                        "normalized_label": "report_number",
                        "raw_value_ocr": "A-001",
                        "extracted_value": "A-001",
                        "page_number": 1,
                        "bounding_box": {
                            "x": 10,
                            "y": 10,
                            "width": 20,
                            "height": 10,
                        },
                        "ocr_confidence": 80.0,
                        "confidence_flag": "normal",
                        "initial_review_recommendation": "pending_review",
                        "review_note": None,
                        "source_word_indices": [0],
                    }
                ],
            }
        ],
        "tables": [],
        "unstructured_text": [],
        "ocr_snapshot": {
            "text_ocr": "REPORT A-001",
            "word_records": [
                {
                    "word_index": 0,
                    "page_number": 1,
                    "text_ocr": "REPORT",
                    "ocr_confidence": 80.0,
                    "source_bbox": {
                        "x": 10,
                        "y": 10,
                        "width": 20,
                        "height": 10,
                    },
                    "redacted": False,
                }
            ],
            "word_count_reported": 1,
            "word_record_count": 1,
            "redacted_word_record_count": 0,
            "word_text_mapping": {
                "text_whitespace_tokens_match_word_records": True,
                "token_assignment_exactly_once": True,
                "word_indexing": "zero-based",
            },
            "coordinate_line_reconstruction": {
                "status": "not_validated",
                "coordinate_cluster_count": 1,
                "ocr_service_text_line_count": 1,
                "every_word_assigned_to_one_spatial_cluster_exactly_once": True,
                "spatial_clusters_match_service_text_lines": True,
                "handling": "Preserve text and words separately.",
            },
            "privacy_redactions": [],
        },
        "review_flags": [],
        "confidence_policy": {
            "score_semantics": "OCR recognition confidence, not extraction correctness.",
            "field_score_source": "Mean confidence of source OCR words.",
            "confidence_flag_rules": {
                "low": "score < 60",
                "normal": "score >= 60",
                "unavailable": "score is null",
            },
            "threshold": 60,
            "threshold_status": "provisional",
            "threshold_validation": "Not empirically validated.",
        },
        "field_value_policy": "The prediction is preserved separately from OCR.",
        "review_status_policy": {
            "pending_review": "Awaiting review.",
            "approved": "Human approved.",
            "needs_human_review": "Requires attention.",
            "ambiguous": "Evidence is ambiguous.",
            "manual_transcription_required": "Human transcription required.",
        },
    }


def valid_ground_truth_record() -> dict:
    return {
        "schema_version": "1.0.0",
        "record_type": "ground_truth",
        "document_id": "test_document",
        "ground_truth_record_id": "test_gt_001",
        "revision": 1,
        "supersedes_ground_truth_record_id": None,
        "created_at": None,
        "annotation_status": "in_progress",
        "page_dimensions": [
            {"page_number": 1, "width_px": 100, "height_px": 100}
        ],
        "provenance": {"annotator_id": None, "completed_at": None},
        "fields": [
            {
                "ground_truth_field_id": "test_gt_field_001",
                "label_transcription": None,
                "field_key": None,
                "ground_truth_value": None,
                "value_status": "pending_annotation",
                "occurrence": 1,
                "source_refs": [],
                "human_review_required": None,
            }
        ],
    }


class ExtractionContractTests(unittest.TestCase):
    def test_valid_extraction_record_parses(self) -> None:
        record = ExtractionRecord.model_validate(valid_extraction_record())

        self.assertEqual(record.document_id, "test_document")
        self.assertEqual(record.sections[0].fields[0].field_id, "test_field_001")

    def test_missing_required_property_fails(self) -> None:
        data = valid_extraction_record()
        del data["extraction_record_id"]

        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

    def test_unknown_properties_are_rejected(self) -> None:
        data = valid_extraction_record()
        data["unexpected"] = True

        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

    def test_invalid_confidence_values_fail(self) -> None:
        for score in (-0.1, 100.1, math.inf, math.nan, True):
            with self.subTest(score=score):
                data = valid_extraction_record()
                data["sections"][0]["fields"][0]["ocr_confidence"] = score

                with self.assertRaises(ValidationError):
                    ExtractionRecord.model_validate(data)

    def test_negative_processing_duration_fails(self) -> None:
        data = valid_extraction_record()
        data["processing"]["ocr_duration_ms"] = -1

        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

    def test_invalid_page_reference_and_out_of_bounds_box_fail(self) -> None:
        data = valid_extraction_record()
        data["sections"][0]["fields"][0]["page_number"] = 2
        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

        data = valid_extraction_record()
        data["sections"][0]["fields"][0]["bounding_box"]["x"] = 95
        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

    def test_duplicate_field_ids_fail(self) -> None:
        data = valid_extraction_record()
        duplicate = copy.deepcopy(data["sections"][0]["fields"][0])
        data["sections"][0]["fields"].append(duplicate)

        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

    def test_invalid_source_word_reference_fails(self) -> None:
        data = valid_extraction_record()
        data["sections"][0]["fields"][0]["source_word_indices"] = [5]

        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)


class GroundTruthContractTests(unittest.TestCase):
    def test_valid_ground_truth_record_parses(self) -> None:
        record = GroundTruthRecord.model_validate(valid_ground_truth_record())

        self.assertEqual(record.ground_truth_record_id, "test_gt_001")

    def test_ground_truth_rejects_prediction_properties(self) -> None:
        data = valid_ground_truth_record()
        data["fields"][0]["extracted_value"] = "prediction"
        data["fields"][0]["extraction_field_id"] = "test_field_001"

        with self.assertRaises(ValidationError):
            GroundTruthRecord.model_validate(data)


class ReviewAndEvaluationContractTests(unittest.TestCase):
    def test_valid_review_and_pending_evaluation_records_parse(self) -> None:
        review = ReviewRecord.model_validate(
            {
                "schema_version": "1.0.0",
                "record_type": "review",
                "document_id": "test_document",
                "review_record_id": "test_review_001",
                "created_at": None,
                "extraction_record_id": "test_extraction_001",
                "events": [],
            }
        )
        evaluation = EvaluationRecord.model_validate(
            {
                "schema_version": "1.0.0",
                "record_type": "evaluation",
                "document_id": "test_document",
                "evaluation_record_id": "test_evaluation_001",
                "created_at": None,
                "extraction_record_id": "test_extraction_001",
                "ground_truth_record_id": None,
                "status": "awaiting_ground_truth",
                "field_alignments": [],
                "table_statuses": [],
                "metrics": None,
            }
        )

        self.assertEqual(review.events, [])
        self.assertEqual(evaluation.status, "awaiting_ground_truth")

    def test_record_and_event_timestamps_must_be_utc_aware(self) -> None:
        data = valid_extraction_record()
        data["created_at"] = "2026-01-01T10:00:00"
        with self.assertRaises(ValidationError):
            ExtractionRecord.model_validate(data)

        event = {
            "event_id": "event_001",
            "occurred_at": "2026-01-01T10:00:00",
            "actor_id": "reviewer_001",
            "field_id": "test_field_001",
            "action": "approved",
        }
        with self.assertRaises(ValidationError):
            ReviewEvent.model_validate(event)

    def test_invalid_review_action_fails(self) -> None:
        event = {
            "event_id": "event_001",
            "occurred_at": datetime.now(timezone.utc),
            "actor_id": "reviewer_001",
            "field_id": "test_field_001",
            "action": "edited",
        }

        with self.assertRaises(ValidationError):
            ReviewEvent.model_validate(event)

    def test_review_transcription_actions_require_a_value(self) -> None:
        event = {
            "event_id": "event_001",
            "occurred_at": datetime.now(timezone.utc),
            "actor_id": "reviewer_001",
            "field_id": "test_field_001",
            "action": ReviewAction.CORRECTED.value,
        }

        with self.assertRaises(ValidationError):
            ReviewEvent.model_validate(event)

    def test_alignment_supports_matched_missed_and_unmatched_fields(self) -> None:
        matched = FieldAlignment.model_validate(
            {
                "alignment_status": "matched",
                "extraction_field_id": "report_002_field_001",
                "ground_truth_field_id": "report_002_gt_field_001",
            }
        )
        missed = FieldAlignment.model_validate(
            {
                "alignment_status": "missed_extraction",
                "extraction_field_id": None,
                "ground_truth_field_id": "report_002_gt_field_002",
            }
        )
        unmatched = FieldAlignment.model_validate(
            {
                "alignment_status": "unmatched_prediction",
                "extraction_field_id": "report_002_field_002",
                "ground_truth_field_id": None,
            }
        )

        self.assertEqual(matched.alignment_status, "matched")
        self.assertEqual(missed.alignment_status, "missed_extraction")
        self.assertEqual(unmatched.alignment_status, "unmatched_prediction")

    def test_alignment_rejects_ids_that_conflict_with_status(self) -> None:
        with self.assertRaises(ValidationError):
            FieldAlignment.model_validate(
                {
                    "alignment_status": "missed_extraction",
                    "extraction_field_id": "report_002_field_001",
                    "ground_truth_field_id": "report_002_gt_field_001",
                }
            )


class MigratedExtractionTests(unittest.TestCase):
    def test_report_002_passes_extraction_model_and_retains_contract_evidence(self) -> None:
        path = ROOT / "data" / "extracted" / "report_002.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        record = ExtractionRecord.model_validate(data)
        fields = [
            field
            for section in record.sections
            for field in section.fields
        ]

        self.assertEqual(len(fields), 24)
        self.assertEqual(
            {field.field_id for field in fields},
            {f"report_002_field_{index:03d}" for index in range(1, 25)},
        )
        self.assertEqual(len(record.ocr_snapshot.word_records), 451)
        self.assertEqual(record.ocr_snapshot.word_count_reported, 451)
        self.assertTrue(
            all(
                field.source_word_indices
                and all(index < 451 for index in field.source_word_indices)
                for field in fields
                if field.source_word_indices
            )
        )
        self.assertEqual(len(record.tables), 2)
        self.assertTrue(
            all(
                table.extraction_status == "not_reconstructed" and not table.rows
                for table in record.tables
            )
        )
        self.assertEqual(len(record.unstructured_text), 5)
        self.assertEqual(len(record.review_flags), 7)
        self.assertEqual(
            record.ocr_snapshot.word_text_mapping.word_indexing,
            "zero-based; exact sequence verified for this response",
        )


if __name__ == "__main__":
    unittest.main()
