import streamlit as st
from pydantic import ValidationError

from app.annotation.sources import PROJECT_ROOT
from app.annotation.storage import GroundTruthStorageError, GroundTruthStore
from app.evaluation.benchmark import (
    aggregate_completed_evaluations,
    build_dataset_checklist,
    canonical_dataset_document_ids,
)
from app.evaluation.engine import (
    AlignmentProposal,
    EvaluationEngine,
    EvaluationInputError,
)
from app.evaluation.storage import (
    EvaluationRecordConflictError,
    EvaluationStorageError,
    EvaluationStore,
)
from app.review.extractions import (
    ExtractionArtifact,
    ExtractionRepository,
    ExtractionRepositoryError,
)
from app.review.storage import ReviewStorageError, ReviewStore, ReviewWriteConflictError
from app.validation.evaluation import EvaluationRecord
from app.validation.extraction import ExtractionField
from app.validation.ground_truth import GroundTruthField, GroundTruthRecord


def render_evaluation_app() -> None:
    st.title("NDTiQ — Extraction evaluation")
    st.caption(
        "Compare immutable extraction predictions with finalized, independent "
        "ground-truth records. Evaluations are saved only after explicit finalization."
    )

    extraction_repository = ExtractionRepository()
    ground_truth_store = GroundTruthStore()
    evaluation_store = EvaluationStore()
    review_store = ReviewStore()
    try:
        artifacts = extraction_repository.list_records()
    except ExtractionRepositoryError as exc:
        st.error(str(exc))
        return
    try:
        benchmark_document_ids = canonical_dataset_document_ids(
            PROJECT_ROOT / "data" / "raw"
        )
        ground_truth_records = [
            record
            for document_id in benchmark_document_ids.values()
            for record in ground_truth_store.records_for_document(document_id)
        ]
        saved_evaluation_records = [
            record
            for document_id in benchmark_document_ids.values()
            for record in evaluation_store.records_for_document(document_id)
        ]
        checklist = build_dataset_checklist(
            raw_directory=PROJECT_ROOT / "data" / "raw",
            extractions=[artifact.record for artifact in artifacts],
            ground_truth_records=ground_truth_records,
            evaluation_records=saved_evaluation_records,
        )
    except (GroundTruthStorageError, EvaluationStorageError, OSError, ValueError) as exc:
        st.error(f"The UT benchmark checklist could not be loaded: {exc}")
        return
    _render_dataset_checklist(checklist)
    _render_aggregate_metrics(saved_evaluation_records)
    if not artifacts:
        st.warning("No valid extraction records were found in data/extracted/.")
        return

    artifacts_by_document: dict[str, list[ExtractionArtifact]] = {}
    for artifact in artifacts:
        artifacts_by_document.setdefault(artifact.record.document_id, []).append(
            artifact
        )
    document_id = st.selectbox(
        "Document",
        options=sorted(artifacts_by_document),
        key="evaluation_document_id",
    )
    document_artifacts = artifacts_by_document[document_id]
    artifacts_by_key = {artifact.key: artifact for artifact in document_artifacts}
    extraction_key = st.selectbox(
        "Extraction revision",
        options=list(artifacts_by_key),
        format_func=lambda key: artifacts_by_key[key].display_label,
        key=f"evaluation_extraction_{document_id}",
    )
    extraction = artifacts_by_key[extraction_key].record

    try:
        ground_truth_records = ground_truth_store.records_for_document(document_id)
    except (GroundTruthStorageError, ValueError) as exc:
        st.error(str(exc))
        return
    finalized_records = [
        record
        for record in ground_truth_records
        if record.document_id == document_id
        and record.annotation_status == "completed"
        and record.provenance.completed_at is not None
    ]
    if not finalized_records:
        st.warning(
            "No finalized ground-truth records exist for this document. "
            "Finalize independent annotation before evaluating."
        )
        return

    records_by_id = {
        record.ground_truth_record_id: record for record in finalized_records
    }
    ground_truth_id = st.selectbox(
        "Ground-truth revision",
        options=list(records_by_id),
        format_func=lambda record_id: _ground_truth_label(records_by_id[record_id]),
        key=f"evaluation_ground_truth_{document_id}",
    )
    ground_truth = records_by_id[ground_truth_id]

    engine = EvaluationEngine(review_store)
    try:
        proposals = engine.propose_alignments(extraction, ground_truth)
    except EvaluationInputError as exc:
        st.error(str(exc))
        return

    extraction_fields = [
        field for section in extraction.sections for field in section.fields
    ]
    extraction_by_id = {field.field_id: field for field in extraction_fields}
    ground_truth_fields = [
        field for field in ground_truth.fields if field.value_status == "present"
    ]
    proposal_by_id = {
        proposal.ground_truth_field_id: proposal for proposal in proposals
    }

    excluded_fields = [
        field for field in ground_truth.fields if field.value_status != "present"
    ]
    if excluded_fields:
        st.info(
            f"{len(excluded_fields)} ground-truth field(s) with non-present values "
            "are excluded from value accuracy. Predictions without a present "
            "ground-truth match remain unmatched."
        )

    st.subheader("Align fields")
    st.caption(
        "Automatic alignment uses exact normalized labels only. Repeated labels "
        "are paired by occurrence and source reading order only when locations "
        "are unambiguous. Resolve remaining choices manually."
    )
    manual_alignments: dict[str, str | None] = {}
    unresolved = []
    selected_prediction_ids: list[str] = []
    for field in ground_truth_fields:
        proposal = proposal_by_id[field.ground_truth_field_id]
        selected_index = _render_alignment_choice(
            document_id=document_id,
            extraction_key=extraction_key,
            ground_truth_id=ground_truth_id,
            ground_truth_field=field,
            proposal=proposal,
            extraction_fields=extraction_fields,
        )
        if selected_index == 0:
            unresolved.append(field.ground_truth_field_id)
        elif selected_index == 1:
            manual_alignments[field.ground_truth_field_id] = None
        else:
            prediction_id = extraction_fields[selected_index - 2].field_id
            manual_alignments[field.ground_truth_field_id] = prediction_id
            selected_prediction_ids.append(prediction_id)

    duplicate_predictions = {
        field_id
        for field_id in selected_prediction_ids
        if selected_prediction_ids.count(field_id) > 1
    }
    if unresolved:
        st.warning(
            f"Choose an alignment or explicitly mark missed for {len(unresolved)} "
            "present ground-truth field(s)."
        )
    if duplicate_predictions:
        st.error(
            "Each extraction field can be aligned to at most one ground-truth field."
        )

    preview_record = None
    can_finalize = not unresolved and not duplicate_predictions
    if can_finalize:
        try:
            preview_record = engine.build_record(
                extraction,
                ground_truth,
                manual_alignments,
            )
        except (ValidationError, ValueError) as exc:
            can_finalize = False
            st.error(str(exc))
        except (ReviewStorageError, ReviewWriteConflictError) as exc:
            can_finalize = False
            st.error(str(exc))

    if preview_record is not None:
        st.subheader("Alignment preview — not saved")
        _render_alignments(preview_record, extraction_by_id, {
            field.ground_truth_field_id: field for field in ground_truth.fields
        })
        _render_metrics(preview_record)

    notice = st.session_state.pop("evaluation_finalized_notice", None)
    if notice:
        st.success(f"Finalized evaluation `{notice}`.")

    if st.button(
        "Finalize evaluation",
        type="primary",
        disabled=not can_finalize or preview_record is None,
        key="evaluation_finalize",
    ):
        try:
            if preview_record is None:
                raise ValueError("A complete evaluation preview is required.")
            saved_path = evaluation_store.save_finalized_record(
                preview_record,
                extraction,
                ground_truth,
            )
        except (
            EvaluationRecordConflictError,
            EvaluationStorageError,
            ValueError,
            ValidationError,
        ) as exc:
            st.error(str(exc))
            return
        st.session_state["evaluation_finalized_notice"] = saved_path.stem
        st.rerun()

    try:
        saved_records = [
            record
            for record in evaluation_store.records_for_document(document_id)
            if record.extraction_record_id == extraction.extraction_record_id
            and record.ground_truth_record_id == ground_truth.ground_truth_record_id
        ]
    except (EvaluationStorageError, ValueError) as exc:
        st.error(str(exc))
        return
    if saved_records:
        with st.expander(f"Finalized snapshots for this revision pair ({len(saved_records)})"):
            for saved_record in saved_records:
                st.markdown(f"**{saved_record.evaluation_record_id}**")
                _render_metrics(saved_record)


def _render_alignment_choice(
    *,
    document_id: str,
    extraction_key: str,
    ground_truth_id: str,
    ground_truth_field: GroundTruthField,
    proposal: AlignmentProposal,
    extraction_fields: list[ExtractionField],
) -> int:
    label = (
        ground_truth_field.label_transcription
        or ground_truth_field.field_key
        or "(unlabelled)"
    )
    source = ground_truth_field.source_refs[0] if ground_truth_field.source_refs else None
    source_note = (
        f"page {source.page_number}" if source is not None else "source location unavailable"
    )
    st.markdown(
        f"**{label}** — occurrence {ground_truth_field.occurrence}, "
        f"expected: {ground_truth_field.ground_truth_value!r} · {source_note}"
    )
    st.caption(f"Alignment suggestion: {proposal.detail}")

    def format_option(option: int) -> str:
        if option == 0:
            return "Choose alignment…"
        if option == 1:
            return "No extraction field (missed)"
        field = extraction_fields[option - 2]
        return _extraction_field_label(field)

    default_index = 0
    if proposal.status == "missed":
        default_index = 1
    elif proposal.status == "automatic":
        default_index = next(
            (
                index + 2
                for index, field in enumerate(extraction_fields)
                if field.field_id == proposal.suggested_extraction_field_id
            ),
            0,
        )
    return st.selectbox(
        "Aligned extraction field",
        options=list(range(len(extraction_fields) + 2)),
        index=default_index,
        format_func=format_option,
        key=(
            f"evaluation_alignment_{document_id}_{extraction_key}_"
            f"{ground_truth_id}_{ground_truth_field.ground_truth_field_id}"
        ),
    )


def _extraction_field_label(field: ExtractionField) -> str:
    return (
        f"{field.label_ocr or '(unlabelled)'}: "
        f"{field.extracted_value!r} · page {field.page_number} · {field.field_id}"
    )


def _ground_truth_label(record: GroundTruthRecord) -> str:
    return f"Revision {record.revision} · {record.ground_truth_record_id}"


def _render_alignments(
    record: EvaluationRecord,
    extraction_by_id: dict[str, ExtractionField],
    ground_truth_by_id: dict[str, GroundTruthField],
) -> None:
    for alignment in record.field_alignments:
        if alignment.alignment_status == "matched":
            prediction = extraction_by_id[alignment.extraction_field_id]
            truth = ground_truth_by_id[alignment.ground_truth_field_id]
            st.write(
                f"Matched — **{truth.label_transcription or truth.field_key}**: "
                f"prediction {prediction.extracted_value!r}, "
                f"ground truth {truth.ground_truth_value!r}; "
                f"exact={alignment.exact_string_correctness}, "
                f"normalized={alignment.field_specific_normalized_correctness} "
                f"({alignment.normalization_method})"
            )
        elif alignment.alignment_status == "missed_extraction":
            truth = ground_truth_by_id[alignment.ground_truth_field_id]
            st.write(
                f"Missed extraction — **{truth.label_transcription or truth.field_key}**: "
                f"{truth.ground_truth_value!r}"
            )
        else:
            prediction = extraction_by_id[alignment.extraction_field_id]
            st.write(
                f"Unmatched prediction — **{prediction.label_ocr}**: "
                f"{prediction.extracted_value!r}"
            )


def _render_metrics(record: EvaluationRecord) -> None:
    metrics = record.metrics
    if metrics is None:
        st.info("Metrics are unavailable until evaluation is complete.")
        return
    st.markdown("**Evaluation metrics**")
    columns = st.columns(5)
    columns[0].metric(
        "Exact field accuracy",
        _percentage(metrics.exact_string_accuracy),
        help="Correct exact-string matches divided by all present ground-truth fields; misses count as incorrect.",
    )
    columns[1].metric(
        "Normalized field accuracy",
        _percentage(metrics.field_specific_normalized_accuracy),
        help="Field-specific deterministic normalization; other fields use exact identity comparison.",
    )
    columns[2].metric(
        "Wrong-field flag rate",
        _percentage(metrics.wrong_field_flag_rate),
        help="Flagged incorrect predictions divided by all incorrect predictions. Missed fields have no prediction to flag.",
    )
    columns[3].metric(
        "False-positive flag rate",
        _percentage(metrics.false_positive_flag_rate),
        help="Correct predictions flagged despite ground truth saying review was not required, divided by all correct predictions.",
    )
    columns[4].metric(
        "Missing-field rate",
        _percentage(metrics.missing_field_rate),
        help=(
            "Present ground-truth fields with no aligned extraction divided by all "
            "present ground-truth fields; null when there are no eligible fields."
        ),
    )
    st.caption(
        f"Eligible ground-truth fields: {metrics.eligible_field_count} · "
        f"Missed: {metrics.missed_ground_truth_fields} · "
        f"Unmatched predictions: {metrics.unmatched_predictions}"
    )
    st.write(
        "Automated processing time per page:",
        _duration(record.processing_time_per_page_ms),
    )
    st.write(
        "Human review active time:",
        _duration(record.human_review_active_duration_ms),
    )
    if record.metric_unavailability_reasons:
        with st.expander("Why metrics or durations are unavailable"):
            for name, reason in record.metric_unavailability_reasons.items():
                st.write(f"**{name}**: {reason}")


def _percentage(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value * 100:.2f}%"


def _duration(value: float | int | None) -> str:
    return "Unavailable" if value is None else f"{value:g} ms"


def _render_dataset_checklist(checklist) -> None:
    st.subheader("13 unique user-confirmed UT benchmark reports")
    st.caption(
        "The canonical `report_001.jpg` is included. Duplicate `report_008.png` "
        "is excluded. Ground truth must be independently read and finalized by a human."
    )
    labels = {
        "source_missing": "Source file missing",
        "pending_extraction": "Pending extraction",
        "pending_ground_truth": "Pending independent ground truth",
        "pending_evaluation": "Ready for field alignment",
        "complete": "Evaluation complete",
    }
    st.table(
        [
            {
                "Report": item.filename,
                "Status": labels[item.status],
                "Extraction revisions": item.extraction_revision_count,
                "Finalized ground-truth revisions": item.finalized_ground_truth_count,
                "Evaluation snapshots": item.evaluation_snapshot_count,
            }
            for item in checklist
        ]
    )
    pending_count = sum(item.status != "complete" for item in checklist)
    st.info(
        f"{pending_count} of {len(checklist)} canonical reports still need "
        "evaluation work. No annotation or evaluation is created automatically."
    )


def _render_aggregate_metrics(records) -> None:
    aggregate = aggregate_completed_evaluations(records)
    st.subheader("Aggregate benchmark metrics")
    if aggregate.document_sample_size == 0:
        st.info(
            "No completed evaluation with present ground-truth fields is available. "
            "Benchmark accuracy is pending independent annotations."
        )
        return
    columns = st.columns(5)
    columns[0].metric(
        "Exact field accuracy",
        _percentage(aggregate.exact_string_accuracy),
    )
    columns[1].metric(
        "Normalized accuracy",
        _percentage(aggregate.field_specific_normalized_accuracy),
    )
    columns[2].metric(
        "Missing-field rate",
        _percentage(aggregate.missing_field_rate),
    )
    columns[3].metric(
        "Wrong-field flag rate",
        _percentage(aggregate.wrong_field_flag_rate),
    )
    columns[4].metric(
        "False-positive flag rate",
        _percentage(aggregate.false_positive_flag_rate),
    )
    st.caption(
        f"Sample size: {aggregate.document_sample_size} document(s) · "
        f"Evaluated fields: {aggregate.evaluated_field_count} · "
        f"Latest complete snapshots: {aggregate.snapshot_count}"
    )
    st.write(
        f"Mean automated processing per page: "
        f"{_duration(aggregate.processing_time_per_page_ms)} "
        f"({aggregate.processing_time_document_count} document(s))."
    )
    st.write(
        f"Mean human-review active time: "
        f"{_duration(aggregate.human_review_active_duration_ms)} "
        f"({aggregate.human_review_document_count} document(s))."
    )
