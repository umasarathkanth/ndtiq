import copy
import hashlib
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.annotation.sources import document_id_for_digest
from app.annotation.storage import GroundTruthStore
from app.evaluation.benchmark import (
    CANONICAL_UT_REPORTS,
    aggregate_completed_evaluations,
    build_dataset_checklist,
)
from app.evaluation.engine import (
    AlignmentResolutionError,
    EvaluationEngine,
    EvaluationInputError,
)
from app.evaluation.storage import (
    EvaluationRecordConflictError,
    EvaluationStore,
)
from app.review.extractions import ExtractionRepository
from app.review.storage import ReviewStore
from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionRecord
from app.validation.ground_truth import GroundTruthRecord
from app.validation.review import ReviewEvent
from app.validation.types import ReviewAction
from test_data_contracts import valid_extraction_record, valid_ground_truth_record

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_UTC = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)


def make_extraction(
    field_specs: list[dict],
    *,
    total_duration_ms: int | None = None,
    stage_durations: tuple[int | None, int | None, int | None, int | None] = (
        None,
        None,
        None,
        None,
    ),
    page_count: int = 1,
) -> ExtractionRecord:
    payload = valid_extraction_record()
    payload["document_metadata"]["page_count"] = page_count
    payload["page_dimensions"] = [
        {"page_number": page, "width_px": 100, "height_px": 100}
        for page in range(1, page_count + 1)
    ]
    payload["processing"].update(
        {
            "preprocessing_duration_ms": stage_durations[0],
            "ocr_duration_ms": stage_durations[1],
            "extraction_duration_ms": stage_durations[2],
            "validation_duration_ms": stage_durations[3],
            "total_processing_duration_ms": total_duration_ms,
        }
    )
    base_field = payload["sections"][0]["fields"][0]
    fields = []
    for index, spec in enumerate(field_specs):
        field = copy.deepcopy(base_field)
        field.update(
            {
                "field_id": spec.get("field_id", f"extract_{index + 1}"),
                "label_ocr": spec.get("label", "Report No"),
                "normalized_label": spec.get("normalized_label", "report_number"),
                "raw_value_ocr": spec.get("value", "A-001"),
                "extracted_value": spec.get("value", "A-001"),
                "page_number": spec.get("page_number", 1),
                "bounding_box": {
                    "x": spec.get("x", 10),
                    "y": spec.get("y", 10 + index * 10),
                    "width": 20,
                    "height": 5,
                },
                "ocr_confidence": spec.get("ocr_confidence", 80.0),
                "confidence_flag": spec.get("confidence_flag", "normal"),
                "initial_review_recommendation": spec.get(
                    "recommendation", "pending_review"
                ),
                "source_word_indices": [0],
            }
        )
        fields.append(field)
    payload["sections"][0]["fields"] = fields
    return ExtractionRecord.model_validate(payload)


def make_ground_truth(
    field_specs: list[dict],
    *,
    record_id: str = "gt_final_001",
    annotation_status: str = "completed",
) -> GroundTruthRecord:
    payload = valid_ground_truth_record()
    payload["ground_truth_record_id"] = record_id
    payload["created_at"] = SYNTHETIC_UTC.isoformat()
    payload["annotation_status"] = annotation_status
    payload["provenance"]["completed_at"] = (
        SYNTHETIC_UTC.isoformat() if annotation_status == "completed" else None
    )
    fields = []
    for index, spec in enumerate(field_specs):
        status = spec.get("status", "present")
        fields.append(
            {
                "ground_truth_field_id": spec.get(
                    "field_id", f"gt_field_{index + 1}"
                ),
                "label_transcription": spec.get("label", "Report No"),
                "field_key": spec.get("field_key", "report_number"),
                "ground_truth_value": (
                    spec.get("value", "A-001") if status == "present" else None
                ),
                "value_status": status,
                "occurrence": spec.get("occurrence", 1),
                "source_refs": [
                    {
                        "page_number": spec.get("page_number", 1),
                        "bounding_box": (
                            {
                                "x": spec.get("x", 10),
                                "y": spec.get("y", 10 + index * 10),
                                "width": 20,
                                "height": 5,
                            }
                            if spec.get("has_bbox", True)
                            else None
                        ),
                        "note": spec.get("note"),
                    }
                ],
                "human_review_required": spec.get("human_review_required"),
            }
        )
    payload["fields"] = fields
    return GroundTruthRecord.model_validate(payload)


class EvaluationEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.review_store = ReviewStore(Path(self.temporary_directory.name) / "reviews")
        self.engine = EvaluationEngine(self.review_store)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_correct_exact_extraction_and_processing_time_per_page(self) -> None:
        extraction = make_extraction(
            [{"field_id": "prediction_1", "value": "A-001"}],
            total_duration_ms=1200,
            page_count=2,
        )
        ground_truth = make_ground_truth([{"value": "A-001"}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.status, "complete")
        self.assertEqual(record.schema_version, "1.2.0")
        self.assertEqual(record.metrics.exact_string_accuracy, 1.0)
        self.assertEqual(record.metrics.field_specific_normalized_accuracy, 1.0)
        self.assertEqual(record.metrics.missing_field_rate, 0.0)
        self.assertEqual(record.processing_time_per_page_ms, 600.0)
        self.assertEqual(record.field_alignments[0].alignment_status, "matched")

    def test_field_specific_normalization_is_distinct_from_exact_string(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "material_prediction",
                    "label": "Material",
                    "normalized_label": "material",
                    "value": " carbon   steel ",
                }
            ]
        )
        ground_truth = make_ground_truth(
            [
                {
                    "field_id": "material_gt",
                    "label": "Material",
                    "field_key": "material",
                    "value": "Carbon Steel",
                }
            ]
        )

        record = self.engine.build_record(extraction, ground_truth)

        alignment = record.field_alignments[0]
        self.assertFalse(alignment.exact_string_correctness)
        self.assertTrue(alignment.field_specific_normalized_correctness)
        self.assertEqual(alignment.normalization_method, "casefold_whitespace")
        self.assertEqual(record.metrics.exact_string_accuracy, 0.0)
        self.assertEqual(record.metrics.field_specific_normalized_accuracy, 1.0)

    def test_incorrect_extraction_counts_as_incorrect_and_can_be_flagged(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "prediction_1",
                    "value": "A-999",
                    "recommendation": "needs_human_review",
                }
            ]
        )
        ground_truth = make_ground_truth([{"value": "A-001"}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.exact_string_accuracy, 0.0)
        self.assertEqual(record.metrics.wrong_field_flag_rate, 1.0)

    def test_human_correction_does_not_turn_prediction_into_success(self) -> None:
        extraction = make_extraction(
            [{"field_id": "prediction_1", "value": "A-999"}],
            total_duration_ms=100,
        )
        ground_truth = make_ground_truth([{"value": "A-001"}])
        self.review_store.append_event(
            document_id=extraction.document_id,
            extraction_record_id=extraction.extraction_record_id,
            event=ReviewEvent(
                event_id="corrected_event",
                occurred_at=SYNTHETIC_UTC,
                actor_id="reviewer_001",
                field_id="prediction_1",
                action=ReviewAction.CORRECTED,
                reviewer_value="A-001",
                active_duration_ms=50,
            ),
        )

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.exact_string_accuracy, 0.0)
        self.assertFalse(record.field_alignments[0].exact_string_correctness)

    def test_missing_extraction_field_counts_as_incorrect(self) -> None:
        extraction = make_extraction([])
        ground_truth = make_ground_truth([{"value": "A-001"}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.missed_ground_truth_fields, 1)
        self.assertEqual(record.metrics.exact_string_accuracy, 0.0)
        self.assertEqual(record.metrics.field_specific_normalized_accuracy, 0.0)
        self.assertEqual(record.metrics.missing_field_rate, 1.0)
        self.assertIsNone(record.metrics.wrong_field_flag_rate)

    def test_missing_field_rate_uses_present_ground_truth_denominator(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "report_id_prediction",
                    "label": "Report No",
                    "normalized_label": "report_number",
                    "value": "A-001",
                }
            ]
        )
        ground_truth = make_ground_truth(
            [
                {"field_id": "report_id_gt", "value": "A-001"},
                {
                    "field_id": "material_gt",
                    "label": "Material",
                    "field_key": "material",
                    "value": "Carbon steel",
                },
            ]
        )

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.eligible_field_count, 2)
        self.assertEqual(record.metrics.missed_ground_truth_fields, 1)
        self.assertEqual(record.metrics.missing_field_rate, 0.5)

    def test_missing_field_rate_is_versioned_in_evaluation_contract(self) -> None:
        record = self.engine.build_record(
            make_extraction([{"field_id": "prediction", "value": "A-001"}]),
            make_ground_truth([{"field_id": "truth", "value": "A-001"}]),
        )
        payload = record.model_dump(mode="python")
        payload["schema_version"] = "1.1.0"

        with self.assertRaises(ValidationError):
            EvaluationRecord.model_validate(payload)

    def test_aggregate_metrics_report_sample_size_and_field_denominators(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "report_id_prediction",
                    "label": "Report No",
                    "normalized_label": "report_number",
                    "value": "A-001",
                }
            ],
            total_duration_ms=120,
        )
        ground_truth = make_ground_truth(
            [
                {"field_id": "report_id_gt", "value": "A-001"},
                {
                    "field_id": "material_gt",
                    "label": "Material",
                    "field_key": "material",
                    "value": "Carbon steel",
                },
            ]
        )
        record = self.engine.build_record(extraction, ground_truth)

        aggregate = aggregate_completed_evaluations([record, record])

        self.assertEqual(aggregate.snapshot_count, 1)
        self.assertEqual(aggregate.document_sample_size, 1)
        self.assertEqual(aggregate.evaluated_field_count, 2)
        self.assertEqual(aggregate.exact_string_accuracy, 0.5)
        self.assertEqual(aggregate.missing_field_rate, 0.5)
        self.assertEqual(aggregate.processing_time_document_count, 1)
        self.assertEqual(aggregate.processing_time_per_page_ms, 120.0)

    def test_aggregate_metrics_selects_latest_snapshot_per_document(self) -> None:
        ground_truth = make_ground_truth([{"value": "A-001"}])
        correct = self.engine.build_record(
            make_extraction([{"field_id": "correct", "value": "A-001"}]),
            ground_truth,
        )
        incorrect = self.engine.build_record(
            make_extraction([{"field_id": "incorrect", "value": "wrong"}]),
            ground_truth,
        )
        older = correct.model_copy(
            update={
                "evaluation_record_id": "eval_older",
                "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            }
        )
        latest = incorrect.model_copy(
            update={
                "evaluation_record_id": "eval_latest",
                "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
            }
        )

        aggregate = aggregate_completed_evaluations([latest, older])

        self.assertEqual(aggregate.snapshot_count, 1)
        self.assertEqual(aggregate.document_sample_size, 1)
        self.assertEqual(aggregate.exact_string_accuracy, 0.0)

    def test_aggregate_metrics_return_null_for_empty_denominators(self) -> None:
        aggregate = aggregate_completed_evaluations([])

        self.assertEqual(aggregate.snapshot_count, 0)
        self.assertEqual(aggregate.document_sample_size, 0)
        self.assertIsNone(aggregate.exact_string_accuracy)
        self.assertIsNone(aggregate.missing_field_rate)
        self.assertIsNone(aggregate.processing_time_per_page_ms)
        self.assertEqual(aggregate.processing_time_document_count, 0)
        self.assertIsNone(aggregate.human_review_active_duration_ms)
        self.assertEqual(aggregate.human_review_document_count, 0)

    def test_benchmark_checklist_excludes_duplicate_report_008(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_directory = Path(temporary_directory) / "raw"
            raw_directory.mkdir()
            for filename in CANONICAL_UT_REPORTS:
                (raw_directory / filename).write_bytes(filename.encode("utf-8"))
            (raw_directory / "report_008.png").write_bytes(b"duplicate source")

            checklist = build_dataset_checklist(
                raw_directory=raw_directory,
                extractions=[],
                ground_truth_records=[],
                evaluation_records=[],
            )

        self.assertEqual(len(checklist), 13)
        self.assertNotIn("report_008.png", {item.filename for item in checklist})
        self.assertEqual(
            {item.status for item in checklist},
            {"pending_extraction"},
        )

    def test_benchmark_requires_evaluation_of_latest_source_revisions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_directory = Path(temporary_directory) / "raw"
            raw_directory.mkdir()
            source_bytes = b"synthetic benchmark source"
            (raw_directory / CANONICAL_UT_REPORTS[0]).write_bytes(source_bytes)
            document_id = document_id_for_digest(
                hashlib.sha256(source_bytes).hexdigest()
            )
            older_extraction = make_extraction(
                [{"field_id": "older", "value": "A-001"}]
            ).model_copy(
                update={
                    "document_id": document_id,
                    "extraction_record_id": "ext_older",
                    "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                }
            )
            latest_extraction = make_extraction(
                [{"field_id": "latest", "value": "A-001"}]
            ).model_copy(
                update={
                    "document_id": document_id,
                    "extraction_record_id": "ext_latest",
                    "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
                }
            )
            older_ground_truth = make_ground_truth(
                [{"field_id": "older_gt", "value": "A-001"}]
            ).model_copy(
                update={
                    "document_id": document_id,
                    "ground_truth_record_id": "gt_older",
                    "revision": 1,
                }
            )
            latest_ground_truth = make_ground_truth(
                [{"field_id": "latest_gt", "value": "A-001"}]
            ).model_copy(
                update={
                    "document_id": document_id,
                    "ground_truth_record_id": "gt_latest",
                    "revision": 2,
                }
            )
            old_evaluation = self.engine.build_record(
                older_extraction,
                older_ground_truth,
            )

            pending = build_dataset_checklist(
                raw_directory=raw_directory,
                extractions=[older_extraction, latest_extraction],
                ground_truth_records=[older_ground_truth, latest_ground_truth],
                evaluation_records=[old_evaluation],
            )
            latest_evaluation = self.engine.build_record(
                latest_extraction,
                latest_ground_truth,
            )
            complete = build_dataset_checklist(
                raw_directory=raw_directory,
                extractions=[older_extraction, latest_extraction],
                ground_truth_records=[older_ground_truth, latest_ground_truth],
                evaluation_records=[old_evaluation, latest_evaluation],
            )

        self.assertEqual(pending[0].status, "pending_evaluation")
        self.assertEqual(pending[0].evaluation_snapshot_count, 1)
        self.assertEqual(complete[0].status, "complete")
        self.assertEqual(complete[0].evaluation_snapshot_count, 2)

    def test_unmatched_extraction_prediction_is_reported(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "prediction_1",
                    "label": "Report No",
                    "normalized_label": "report_number",
                    "value": "A-001",
                },
                {
                    "field_id": "prediction_extra",
                    "label": "Unrequested indication",
                    "normalized_label": "unrequested_indication",
                    "value": "linear indication",
                    "y": 40,
                    "recommendation": "needs_human_review",
                },
            ]
        )
        ground_truth = make_ground_truth([{"value": "A-001"}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.unmatched_predictions, 1)
        self.assertIn(
            "prediction_extra",
            {
                item.extraction_field_id
                for item in record.field_alignments
                if item.alignment_status == "unmatched_prediction"
            },
        )
        self.assertEqual(record.metrics.wrong_field_flag_rate, 1.0)

    def test_repeated_labels_align_by_occurrence_and_source_location(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "thickness_first",
                    "label": "Thickness",
                    "normalized_label": "thickness",
                    "value": "4 mm",
                    "y": 10,
                },
                {
                    "field_id": "thickness_second",
                    "label": "Thickness",
                    "normalized_label": "thickness",
                    "value": "6 mm",
                    "y": 40,
                },
            ]
        )
        ground_truth = make_ground_truth(
            [
                {
                    "field_id": "thickness_gt_1",
                    "label": "Thickness",
                    "field_key": "thickness",
                    "value": "4 mm",
                    "occurrence": 1,
                    "y": 10,
                },
                {
                    "field_id": "thickness_gt_2",
                    "label": "Thickness",
                    "field_key": "thickness",
                    "value": "6 mm",
                    "occurrence": 2,
                    "y": 40,
                },
            ]
        )

        proposals = self.engine.propose_alignments(extraction, ground_truth)
        record = self.engine.build_record(extraction, ground_truth)

        self.assertTrue(all(item.status == "automatic" for item in proposals))
        self.assertEqual(record.metrics.exact_string_accuracy, 1.0)
        self.assertEqual(
            {
                item.ground_truth_field_id: item.extraction_field_id
                for item in record.field_alignments
            },
            {
                "thickness_gt_1": "thickness_first",
                "thickness_gt_2": "thickness_second",
            },
        )

    def test_ambiguous_alignment_requires_manual_selection(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "thickness_a",
                    "label": "Thickness",
                    "normalized_label": "thickness",
                    "value": "4 mm",
                    "y": 10,
                },
                {
                    "field_id": "thickness_b",
                    "label": "Thickness",
                    "normalized_label": "thickness",
                    "value": "6 mm",
                    "y": 40,
                },
            ]
        )
        ground_truth = make_ground_truth(
            [
                {
                    "field_id": "thickness_gt",
                    "label": "Thickness",
                    "field_key": "thickness",
                    "value": "6 mm",
                    "occurrence": 1,
                    "has_bbox": False,
                }
            ]
        )

        proposal = self.engine.propose_alignments(extraction, ground_truth)[0]
        self.assertEqual(proposal.status, "ambiguous")
        with self.assertRaises(AlignmentResolutionError):
            self.engine.build_record(extraction, ground_truth)

        record = self.engine.build_record(
            extraction,
            ground_truth,
            {"thickness_gt": "thickness_b"},
        )
        self.assertEqual(record.metrics.exact_string_accuracy, 1.0)
        self.assertEqual(record.metrics.unmatched_predictions, 1)

    def test_wrong_and_false_positive_flag_rates_use_their_denominators(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "wrong_flagged",
                    "label": "Report No",
                    "normalized_label": "report_number",
                    "value": "A-999",
                    "recommendation": "needs_human_review",
                },
                {
                    "field_id": "correct_flagged",
                    "label": "Material",
                    "normalized_label": "material",
                    "value": "Steel",
                    "recommendation": "ambiguous",
                    "y": 30,
                },
                {
                    "field_id": "correct_unflagged",
                    "label": "NDT Method",
                    "normalized_label": "ndt_method",
                    "value": "UT",
                    "y": 50,
                },
            ]
        )
        ground_truth = make_ground_truth(
            [
                {"field_id": "gt_report", "value": "A-001"},
                {
                    "field_id": "gt_material",
                    "label": "Material",
                    "field_key": "material",
                    "value": "Steel",
                    "y": 30,
                    "human_review_required": False,
                },
                {
                    "field_id": "gt_method",
                    "label": "NDT Method",
                    "field_key": "ndt_method",
                    "value": "UT",
                    "y": 50,
                    "human_review_required": False,
                },
            ]
        )

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.wrong_field_flag_rate, 1.0)
        self.assertEqual(record.metrics.false_positive_flag_rate, 0.5)

    def test_null_duration_and_flag_metrics_include_clear_reasons(self) -> None:
        extraction = make_extraction([{"field_id": "prediction_1"}])
        ground_truth = make_ground_truth([{"human_review_required": None}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertIsNone(record.processing_time_per_page_ms)
        self.assertIsNone(record.human_review_active_duration_ms)
        self.assertIsNone(record.metrics.false_positive_flag_rate)
        self.assertIn(
            "processing_time_per_page_ms",
            record.metric_unavailability_reasons,
        )
        self.assertIn(
            "human_review_active_duration_ms",
            record.metric_unavailability_reasons,
        )
        self.assertIn("false_positive_flag_rate", record.metric_unavailability_reasons)
        self.assertEqual(
            EvaluationRecord.model_validate_json(record.model_dump_json()),
            record,
        )
        incomplete_reasons = record.model_dump(mode="python")
        incomplete_reasons["metric_unavailability_reasons"].pop(
            "processing_time_per_page_ms"
        )
        with self.assertRaises(ValidationError):
            EvaluationRecord.model_validate(incomplete_reasons)

    def test_human_review_time_is_measured_separately(self) -> None:
        extraction = make_extraction(
            [{"field_id": "prediction_1"}],
            total_duration_ms=500,
        )
        ground_truth = make_ground_truth([{}])
        self.review_store.append_event(
            document_id=extraction.document_id,
            extraction_record_id=extraction.extraction_record_id,
            event=ReviewEvent(
                event_id="event_001",
                occurred_at=SYNTHETIC_UTC,
                actor_id="reviewer_001",
                field_id="prediction_1",
                action=ReviewAction.APPROVED,
                active_duration_ms=125,
            ),
        )

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.total_processing_duration_ms, 500)
        self.assertEqual(record.human_review_active_duration_ms, 125)

    def test_processing_duration_can_sum_complete_measured_stages(self) -> None:
        extraction = make_extraction(
            [{"field_id": "prediction_1"}],
            stage_durations=(10, 20, 30, 40),
        )
        ground_truth = make_ground_truth([{}])

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.total_processing_duration_ms, 100)
        self.assertEqual(record.processing_time_per_page_ms, 100.0)

    def test_evaluation_requires_finalized_ground_truth(self) -> None:
        with self.assertRaises(EvaluationInputError):
            self.engine.build_record(
                make_extraction([{"field_id": "prediction_1"}]),
                make_ground_truth([{}], annotation_status="in_progress"),
            )

    def test_predictions_matching_illegible_fields_are_not_value_matches(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "illegible_prediction",
                    "label": "Serial No",
                    "normalized_label": "serial_number",
                    "value": "S-001",
                }
            ]
        )
        ground_truth = make_ground_truth(
            [
                {
                    "field_id": "illegible_gt",
                    "label": "Serial No",
                    "field_key": "serial_number",
                    "status": "illegible",
                }
            ]
        )

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.eligible_field_count, 0)
        self.assertEqual(record.metrics.unmatched_predictions, 1)
        self.assertIsNone(record.metrics.exact_string_accuracy)
        self.assertIsNone(record.metrics.missing_field_rate)
        self.assertIn("missing_field_rate", record.metric_unavailability_reasons)

    def test_present_ground_truth_without_source_reference_remains_evaluable(self) -> None:
        extraction = make_extraction(
            [
                {
                    "field_id": "prediction_1",
                    "label": "Report No",
                    "normalized_label": "report_number",
                    "value": "A-001",
                }
            ]
        )
        ground_truth_payload = make_ground_truth([{"value": "A-001"}]).model_dump()
        ground_truth_payload["fields"][0]["source_refs"] = []
        ground_truth = GroundTruthRecord.model_validate(ground_truth_payload)

        record = self.engine.build_record(extraction, ground_truth)

        self.assertEqual(record.metrics.eligible_field_count, 1)
        self.assertEqual(record.metrics.exact_string_accuracy, 1.0)
        self.assertEqual(record.field_alignments[0].alignment_status, "matched")


class EvaluationStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.extraction = make_extraction([{"field_id": "prediction_1"}])
        self.ground_truth = make_ground_truth([{}])
        self.store = EvaluationStore(self.root / "evaluations")
        self.record = EvaluationEngine(
            ReviewStore(self.root / "reviews")
        ).build_record(self.extraction, self.ground_truth)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_saves_exclusive_immutable_record_and_validates_references(self) -> None:
        path = self.store.save_finalized_record(
            self.record,
            self.extraction,
            self.ground_truth,
        )
        before = path.read_bytes()

        with self.assertRaises(EvaluationRecordConflictError):
            self.store.save_finalized_record(
                self.record,
                self.extraction,
                self.ground_truth,
            )
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(
            self.store.records_for_document(self.extraction.document_id),
            [self.record],
        )

    def test_rejects_complete_evaluation_without_creation_timestamp(self) -> None:
        data = self.record.model_dump(mode="python")
        data["created_at"] = None
        record_without_timestamp = EvaluationRecord.model_validate(data)

        with self.assertRaises(ValueError):
            self.store.save_finalized_record(
                record_without_timestamp,
                self.extraction,
                self.ground_truth,
            )

    def test_rejects_mismatched_and_invalid_source_references(self) -> None:
        data = self.record.model_dump(mode="python")
        data["extraction_record_id"] = "different_extraction"
        invalid_reference = EvaluationRecord.model_validate(data)
        with self.assertRaises(ValueError):
            self.store.save_finalized_record(
                invalid_reference,
                self.extraction,
                self.ground_truth,
            )

        other_document = make_extraction(
            [{"field_id": "prediction_1"}]
        ).model_copy(update={"document_id": "other_document"})
        with self.assertRaises(ValueError):
            self.store.save_finalized_record(
                self.record,
                other_document,
                self.ground_truth,
            )

    def test_extraction_and_ground_truth_files_are_not_modified(self) -> None:
        extraction_path = self.root / "extraction.json"
        ground_truth_path = self.root / "ground_truth.json"
        extraction_path.write_text(
            self.extraction.model_dump_json(indent=2),
            encoding="utf-8",
        )
        ground_truth_path.write_text(
            self.ground_truth.model_dump_json(indent=2),
            encoding="utf-8",
        )
        extraction_before = hashlib.sha256(extraction_path.read_bytes()).digest()
        ground_truth_before = hashlib.sha256(ground_truth_path.read_bytes()).digest()

        self.store.save_finalized_record(
            self.record,
            self.extraction,
            self.ground_truth,
        )

        self.assertEqual(
            hashlib.sha256(extraction_path.read_bytes()).digest(),
            extraction_before,
        )
        self.assertEqual(
            hashlib.sha256(ground_truth_path.read_bytes()).digest(),
            ground_truth_before,
        )

    def test_evaluation_data_is_git_ignored(self) -> None:
        result = subprocess.run(
            [
                "git",
                "check-ignore",
                "--no-index",
                "--",
                "data/evaluations/synthetic_document/evaluation.json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class EvaluationUITests(unittest.TestCase):
    def test_no_evaluation_is_saved_until_explicit_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            extraction_directory = root / "extracted"
            extraction_record = make_extraction(
                [{"field_id": "prediction_1"}]
            )
            document_directory = extraction_directory / extraction_record.document_id
            document_directory.mkdir(parents=True)
            extraction_path = (
                document_directory / f"{extraction_record.extraction_record_id}.json"
            )
            extraction_path.write_text(
                extraction_record.model_dump_json(indent=2),
                encoding="utf-8",
            )

            ground_truth_store = GroundTruthStore(root / "ground_truth")
            ground_truth_record = make_ground_truth([{}])
            ground_truth_path = ground_truth_store.save_finalized_record(
                ground_truth_record
            )
            extraction_repository = ExtractionRepository(extraction_directory)
            evaluation_directory = root / "evaluations"
            evaluation_store = EvaluationStore(evaluation_directory)
            review_store = ReviewStore(root / "reviews")

            with (
                patch(
                    "app.evaluation.ui.ExtractionRepository",
                    return_value=extraction_repository,
                ),
                patch(
                    "app.evaluation.ui.GroundTruthStore",
                    return_value=ground_truth_store,
                ),
                patch(
                    "app.evaluation.ui.EvaluationStore",
                    return_value=evaluation_store,
                ),
                patch(
                    "app.evaluation.ui.ReviewStore",
                    return_value=review_store,
                ),
            ):
                app = AppTest.from_file(str(ROOT / "evaluation_app.py")).run(
                    timeout=10
                )

                self.assertFalse(app.exception)
                self.assertFalse(evaluation_directory.exists())
                finalize_button = next(
                    button
                    for button in app.button
                    if button.label == "Finalize evaluation"
                )
                finalize_button.click().run()

                self.assertFalse(app.exception)
                saved_records = evaluation_store.records_for_document(
                    extraction_record.document_id
                )
                self.assertEqual(len(saved_records), 1)
                self.assertTrue(ground_truth_path.is_file())
                self.assertEqual(
                    extraction_path.read_text(encoding="utf-8"),
                    extraction_record.model_dump_json(indent=2),
                )
                self.assertTrue(
                    any(
                        item.value.startswith("Finalized evaluation")
                        for item in app.success
                    )
                )

    def test_incomplete_ambiguous_alignment_cannot_be_finalized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            extraction = make_extraction(
                [
                    {
                        "field_id": "thickness_a",
                        "label": "Thickness",
                        "normalized_label": "thickness",
                        "value": "4 mm",
                        "y": 10,
                    },
                    {
                        "field_id": "thickness_b",
                        "label": "Thickness",
                        "normalized_label": "thickness",
                        "value": "6 mm",
                        "y": 40,
                    },
                ]
            )
            extraction_directory = root / "extracted"
            document_directory = extraction_directory / extraction.document_id
            document_directory.mkdir(parents=True)
            (document_directory / f"{extraction.extraction_record_id}.json").write_text(
                extraction.model_dump_json(indent=2),
                encoding="utf-8",
            )
            ground_truth_store = GroundTruthStore(root / "ground_truth")
            ground_truth_store.save_finalized_record(
                make_ground_truth(
                    [
                        {
                            "field_id": "thickness_gt",
                            "label": "Thickness",
                            "field_key": "thickness",
                            "value": "6 mm",
                            "has_bbox": False,
                        }
                    ]
                )
            )
            evaluation_directory = root / "evaluations"

            with (
                patch(
                    "app.evaluation.ui.ExtractionRepository",
                    return_value=ExtractionRepository(extraction_directory),
                ),
                patch(
                    "app.evaluation.ui.GroundTruthStore",
                    return_value=ground_truth_store,
                ),
                patch(
                    "app.evaluation.ui.EvaluationStore",
                    return_value=EvaluationStore(evaluation_directory),
                ),
                patch(
                    "app.evaluation.ui.ReviewStore",
                    return_value=ReviewStore(root / "reviews"),
                ),
            ):
                app = AppTest.from_file(str(ROOT / "evaluation_app.py")).run(
                    timeout=10
                )

            self.assertFalse(app.exception)
            finalize_button = next(
                button
                for button in app.button
                if button.label == "Finalize evaluation"
            )
            self.assertTrue(finalize_button.disabled)
            self.assertFalse(app.success)
            self.assertFalse(evaluation_directory.exists())


if __name__ == "__main__":
    unittest.main()
