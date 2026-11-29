import streamlit as st

from app.exports import (
    RECORD_TYPE_LABELS,
    ExportError,
    ExportRepository,
    ExportRecordType,
    build_extraction_csv_download,
    build_json_download,
)


def render_export_page() -> None:
    st.header("Export")
    st.caption(
        "Download an exact record revision as full-fidelity JSON. Extraction "
        "records can also be downloaded as a field-level CSV."
    )

    repository = ExportRepository()
    try:
        document_ids = repository.list_document_ids()
    except ExportError as exc:
        st.error(str(exc))
        return
    if not document_ids:
        st.info("No extraction, ground-truth, review, or evaluation records are available.")
        return

    document_id = st.selectbox(
        "Document",
        options=document_ids,
        key="export_document_id",
    )
    record_type = st.selectbox(
        "Record type",
        options=list(RECORD_TYPE_LABELS),
        format_func=lambda value: RECORD_TYPE_LABELS[value],
        key="export_record_type",
    )
    selected_type: ExportRecordType = record_type
    try:
        artifacts = repository.list_records(document_id, selected_type)
    except ExportError as exc:
        st.error(str(exc))
        return
    if not artifacts:
        st.warning(
            f"No {RECORD_TYPE_LABELS[selected_type].lower()} records are available "
            "for this document."
        )
        return

    artifacts_by_id = {artifact.record_id: artifact for artifact in artifacts}
    record_id = st.selectbox(
        "Exact record revision",
        options=list(artifacts_by_id),
        key=f"export_record_id_{document_id}_{selected_type}",
    )
    artifact = artifacts_by_id[record_id]
    st.write(f"Document ID: `{artifact.document_id}`")
    st.write(f"Record type: **{RECORD_TYPE_LABELS[selected_type]}**")
    st.write(f"Record ID: `{artifact.record_id}`")

    export_format = st.selectbox(
        "Format",
        options=("JSON", "CSV") if selected_type == "extraction" else ("JSON",),
        key=f"export_format_{document_id}_{selected_type}_{record_id}",
    )
    try:
        download = (
            build_extraction_csv_download(artifact)
            if export_format == "CSV"
            else build_json_download(artifact)
        )
    except ExportError as exc:
        st.error(str(exc))
        return

    if export_format == "CSV":
        st.caption(
            "CSV contains one row per extracted field. Null or unavailable values "
            "are empty cells; source word indices are encoded as a JSON array. "
            "CSV does not include the full OCR snapshot or reviewer corrections."
        )
    else:
        st.caption("JSON preserves the complete selected record structure.")
    st.download_button(
        "Download selected record",
        data=download.data,
        file_name=download.filename,
        mime=download.mime_type,
        key=f"export_download_{document_id}_{selected_type}_{record_id}_{export_format}",
    )
