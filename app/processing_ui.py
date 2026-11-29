import streamlit as st

from app.pipeline.service import DocumentProcessingError
from app.pipeline.storage import ExtractionStorageError
from app.uploads import (
    MAX_UPLOAD_SIZE_MB,
    StoredUpload,
    UploadStorageError,
    UploadValidationError,
    process_or_reuse_uploaded_source,
    process_uploaded_source,
    save_uploaded_source,
)
from app.validation.extraction import ExtractionRecord


def render_processing_page() -> None:
    st.header("Document Processing")
    st.caption(
        "Upload a PDF, JPG, or PNG report. The source and extraction stay local; "
        "OCR is sent only to the configured local Docker service."
    )
    uploaded_file = st.file_uploader(
        "Inspection report",
        type=["pdf", "jpg", "jpeg", "png"],
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        help=f"Maximum upload size: {MAX_UPLOAD_SIZE_MB} MiB.",
        key="ndtiq_document_upload",
    )
    submitted = st.button(
        "Upload and process",
        type="primary",
        disabled=uploaded_file is None,
        key="ndtiq_upload_process",
    )

    if submitted and uploaded_file is not None:
        st.session_state.pop("ndtiq_upload_result", None)
        stored: StoredUpload | None = None
        try:
            stored = save_uploaded_source(
                uploaded_file.name,
                uploaded_file.getvalue(),
            )
            with st.spinner("Processing document with the local OCR service..."):
                outcome = process_or_reuse_uploaded_source(stored)
        except (
            UploadValidationError,
            UploadStorageError,
            DocumentProcessingError,
            ExtractionStorageError,
            OSError,
            ValueError,
        ) as exc:
            if stored is not None:
                st.info(
                    f"The validated source is saved locally as `{stored.path.name}`. "
                    "Processing did not complete; you can retry it."
                )
            st.error(f"Could not process this upload: {exc}")
        else:
            st.session_state["ndtiq_upload_result"] = {
                "record": outcome.record,
                "stored": stored,
                "reused_existing_record": outcome.reused_existing_record,
            }

    result = st.session_state.get("ndtiq_upload_result")
    if result is not None:
        stored = result["stored"]
        if result["reused_existing_record"]:
            st.info(
                "This source already has an extraction. The latest record is shown "
                "without creating another one."
            )
            if st.button(
                "Run a new extraction",
                key=f"ndtiq_reprocess_{result['record'].extraction_record_id}",
            ):
                try:
                    with st.spinner("Processing document with the local OCR service..."):
                        record = process_uploaded_source(stored)
                except (
                    UploadValidationError,
                    UploadStorageError,
                    DocumentProcessingError,
                    ExtractionStorageError,
                    OSError,
                    ValueError,
                ) as exc:
                    st.error(f"Could not process this upload: {exc}")
                else:
                    st.session_state["ndtiq_upload_result"] = {
                        "record": record,
                        "stored": stored,
                        "reused_existing_record": False,
                        "reprocessed": True,
                    }
                    st.rerun()
        elif stored.duplicate_content:
            if result.get("reprocessed"):
                st.info(
                    "A new extraction record was created from the existing source "
                    f"`{stored.path.name}`."
                )
            else:
                st.info(
                    "This content already exists in the local source store. "
                    f"Reusing `{stored.path.name}`; processing completed because no "
                    "prior extraction was found."
                )
        else:
            st.success(f"Source saved locally as `{stored.path.name}`.")
        _render_extraction_result(result["record"])


def _render_extraction_result(record: ExtractionRecord) -> None:
    st.subheader("Processing complete")
    duration = record.processing.total_processing_duration_ms
    metric_columns = st.columns(3)
    metric_columns[0].metric("Pages", record.document_metadata.page_count)
    metric_columns[1].metric(
        "Automated processing",
        "Unavailable" if duration is None else f"{duration} ms",
    )
    metric_columns[2].metric(
        "Fields proposed",
        sum(len(section.fields) for section in record.sections),
    )
    st.caption(
        f"Document ID: `{record.document_id}` · "
        f"Extraction record ID: `{record.extraction_record_id}`"
    )
    st.caption(f"Stored source: `{record.document_metadata.source_filename}`")

    st.subheader("Extracted sections and fields")
    for section in record.sections:
        st.markdown(f"**{section.section_name}**")
        if not section.fields:
            st.info("No field candidates were detected in this section.")
            continue
        for field in section.fields:
            with st.container(border=True):
                st.markdown(f"**Original OCR label:** {field.label_ocr or '(none)'}")
                st.write(
                    "Extracted candidate:",
                    field.extracted_value
                    if field.extracted_value is not None
                    else "(no value associated)",
                )
                ocr_confidence = (
                    "unavailable"
                    if field.ocr_confidence is None
                    else f"{field.ocr_confidence:g}/100"
                )
                extraction_confidence = (
                    "not scored"
                    if field.extraction_confidence is None
                    else f"{field.extraction_confidence:g}/100"
                )
                st.caption(
                    f"OCR confidence: {ocr_confidence} · "
                    f"Confidence flag: {field.confidence_flag.value} · "
                    f"Extraction confidence: {extraction_confidence} · "
                    f"Initial review recommendation: "
                    f"{field.initial_review_recommendation.value.replace('_', ' ')}"
                )
