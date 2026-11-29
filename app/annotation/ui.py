import streamlit as st
from pydantic import ValidationError

from app.annotation.sources import (
    LoadedSource,
    RawSourceRepository,
    SourceDocumentError,
)
from app.annotation.storage import (
    GroundTruthStorageError,
    GroundTruthStore,
    RecordConflictError,
)
from app.validation.types import BoundingBox, SourceReference

VALUE_STATUSES = ("present", "illegible", "not_present", "not_applicable")
PREVIEW_BASE_WIDTH_PX = 440
PANE_HEIGHT_PX = 700


def render_app() -> None:
    st.set_page_config(page_title="NDTiQ Ground Truth", layout="wide")
    st.title("NDTiQ — Ground-truth annotation")
    st.caption(
        "Inspect the original source document and transcribe independently. "
        "No OCR or extraction suggestions are loaded."
    )

    repository = RawSourceRepository()
    store = GroundTruthStore()
    drafts_by_document = st.session_state.setdefault(
        "annotation_drafts_by_document", {}
    )
    previous_document_id = st.session_state.get("annotation_document_id")
    if previous_document_id and "annotation_fields" in st.session_state:
        drafts_by_document[previous_document_id] = st.session_state["annotation_fields"]
    try:
        filenames = repository.list_source_names()
    except SourceDocumentError as exc:
        st.error(str(exc))
        return
    if not filenames:
        st.warning("No supported PDF, JPG, or PNG reports were found in data/raw/.")
        return

    preview_column, annotation_column = st.columns([1, 1.25], gap="medium")
    with preview_column:
        with st.container(height=PANE_HEIGHT_PX, border=True):
            selected_filename = st.selectbox("Source report", filenames)
            if st.session_state.get("annotation_selected_filename") != selected_filename:
                try:
                    loaded_source = repository.load(selected_filename)
                except SourceDocumentError as exc:
                    st.error(str(exc))
                    return
                st.session_state["annotation_selected_filename"] = selected_filename
                st.session_state["annotation_loaded_source"] = loaded_source
                st.session_state["annotation_document_id"] = loaded_source.document_id
                st.session_state["annotation_fields"] = drafts_by_document.get(
                    loaded_source.document_id, []
                )

            source: LoadedSource = st.session_state["annotation_loaded_source"]
            try:
                saved_records = store.records_for_document(source.document_id)
            except GroundTruthStorageError as exc:
                st.error(str(exc))
                return

            st.caption(
                f"{source.filename} · Finalized revisions: {len(saved_records)} · "
                "Current draft: not saved"
            )
            st.subheader("Source document")
            page_number = st.selectbox(
                "Inspect page",
                options=[page.page_number for page in source.pages],
                format_func=lambda value: f"Page {value} of {len(source.pages)}",
                key=f"annotation_view_page_{source.document_id}",
            )
            page = source.pages[page_number - 1]
            st.caption(f"Current page: {page.page_number} of {len(source.pages)}")
            zoom_percent = st.slider(
                "Preview zoom",
                min_value=50,
                max_value=150,
                value=100,
                step=25,
                format="%d%%",
                key=f"annotation_preview_zoom_{source.document_id}",
            )
            preview_width = round(
                min(page.width_px, PREVIEW_BASE_WIDTH_PX) * zoom_percent / 100
            )
            st.image(
                page.image_bytes,
                caption=f"{source.filename} — page {page.page_number}",
                width=max(1, preview_width),
            )

    with annotation_column:
        with st.container(height=PANE_HEIGHT_PX, border=True):
            st.subheader("Transcribe fields")
            for field_draft in list(st.session_state["annotation_fields"]):
                field_id = field_draft["ground_truth_field_id"]
                _initialize_field_state(field_id, page_count=len(source.pages))
                with st.container(border=True):
                    header_columns = st.columns([3, 1])
                    with header_columns[0]:
                        st.caption(f"Ground-truth field ID: `{field_id}`")
                    with header_columns[1]:
                        if st.button("Remove", key=_key(field_id, "remove")):
                            _remove_field_state(field_id)
                            st.rerun()

                    columns = st.columns([1, 1])
                    with columns[0]:
                        st.text_input("Label transcription", key=_key(field_id, "label"))
                        st.text_input(
                            "Optional annotator-defined field key",
                            key=_key(field_id, "field_key"),
                        )
                    with columns[1]:
                        st.selectbox(
                            "Value status",
                            VALUE_STATUSES,
                            key=_key(field_id, "value_status"),
                        )
                        if st.session_state[_key(field_id, "value_status")] == "present":
                            st.text_area(
                                "Ground-truth value",
                                key=_key(field_id, "ground_truth_value"),
                            )
                        else:
                            st.caption("This status stores a null ground-truth value.")

                    location_columns = st.columns([1, 1])
                    with location_columns[0]:
                        field_page_number = st.selectbox(
                            "Source page",
                            options=[item.page_number for item in source.pages],
                            key=_key(field_id, "source_page"),
                        )
                    with location_columns[1]:
                        st.number_input(
                            "Occurrence (for repeated labels)",
                            min_value=1,
                            step=1,
                            key=_key(field_id, "occurrence"),
                        )
                    st.checkbox(
                        "Add bounding box",
                        key=_key(field_id, "include_bbox"),
                    )

                    if st.session_state[_key(field_id, "include_bbox")]:
                        field_page = source.pages[field_page_number - 1]
                        st.caption(
                            "Coordinates are pixels on the selected source page "
                            f"({field_page.width_px} × {field_page.height_px})."
                        )
                        bbox_columns = st.columns(4)
                        for column, coordinate, maximum in zip(
                            bbox_columns,
                            ("x", "y", "width", "height"),
                            (
                                field_page.width_px,
                                field_page.height_px,
                                field_page.width_px,
                                field_page.height_px,
                            ),
                        ):
                            with column:
                                st.number_input(
                                    coordinate,
                                    min_value=0 if coordinate in {"x", "y"} else 1,
                                    max_value=maximum,
                                    step=1,
                                    key=_key(field_id, coordinate),
                                )
                    st.text_input(
                        "Optional source-location note",
                        key=_key(field_id, "source_note"),
                    )

            controls = st.columns([1, 1, 4])
            with controls[0]:
                if st.button("Add field"):
                    field_id = store.new_field_id()
                    st.session_state["annotation_fields"].append(
                        {"ground_truth_field_id": field_id}
                    )
                    st.rerun()
            with controls[1]:
                finalize = st.button("Finalize and save", type="primary")

            last_saved = st.session_state.pop("annotation_last_saved", None)
            if last_saved:
                st.success(f"Saved finalized ground-truth record `{last_saved}`.")

            if finalize:
                try:
                    fields = [
                        _field_from_state(field_draft["ground_truth_field_id"], store)
                        for field_draft in st.session_state["annotation_fields"]
                    ]
                    record = store.create_finalized_record(
                        document_id=source.document_id,
                        page_dimensions=source.page_dimensions,
                        fields=fields,
                    )
                    store.save_finalized_record(record)
                except (ValidationError, ValueError, RecordConflictError) as exc:
                    _show_validation_error(exc)
                    return
                except GroundTruthStorageError as exc:
                    st.error(str(exc))
                    return
                except OSError:
                    st.error("The ground-truth record could not be saved.")
                    return

                st.session_state["annotation_fields"] = []
                drafts_by_document[source.document_id] = []
                st.session_state["annotation_last_saved"] = record.ground_truth_record_id
                st.rerun()


def _field_from_state(
    field_id: str,
    store: GroundTruthStore,
):
    status = st.session_state[_key(field_id, "value_status")]
    value = st.session_state.get(_key(field_id, "ground_truth_value"), "")
    ground_truth_value = value if status == "present" and value.strip() else None
    page_number = st.session_state[_key(field_id, "source_page")]
    bbox = None
    if st.session_state[_key(field_id, "include_bbox")]:
        bbox = BoundingBox(
            x=st.session_state[_key(field_id, "x")],
            y=st.session_state[_key(field_id, "y")],
            width=st.session_state[_key(field_id, "width")],
            height=st.session_state[_key(field_id, "height")],
        )
    note = st.session_state[_key(field_id, "source_note")]
    source_ref = SourceReference(
        page_number=page_number,
        bounding_box=bbox,
        note=note.strip() or None,
    )
    return store.create_field(
        label_transcription=st.session_state[_key(field_id, "label")].strip() or None,
        field_key=st.session_state[_key(field_id, "field_key")].strip() or None,
        ground_truth_value=ground_truth_value,
        value_status=status,
        occurrence=st.session_state[_key(field_id, "occurrence")],
        source_ref=source_ref,
    )


def _initialize_field_state(field_id: str, page_count: int) -> None:
    defaults = {
        "label": "",
        "field_key": "",
        "value_status": "present",
        "ground_truth_value": "",
        "source_page": 1,
        "include_bbox": False,
        "occurrence": 1,
        "source_note": "",
        "x": 0,
        "y": 0,
        "width": 1,
        "height": 1,
    }
    for name, value in defaults.items():
        key = _key(field_id, name)
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state[_key(field_id, "source_page")] > page_count:
        st.session_state[_key(field_id, "source_page")] = 1


def _remove_field_state(field_id: str) -> None:
    st.session_state["annotation_fields"] = [
        item
        for item in st.session_state["annotation_fields"]
        if item["ground_truth_field_id"] != field_id
    ]
    prefix = f"annotation_field_{field_id}_"
    for key in list(st.session_state.keys()):
        if key.startswith(prefix):
            del st.session_state[key]


def _key(field_id: str, name: str) -> str:
    return f"annotation_field_{field_id}_{name}"


def _show_validation_error(error: Exception) -> None:
    if isinstance(error, ValidationError):
        details = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        ]
        st.error("Please correct the annotation: " + "; ".join(details))
    else:
        st.error(str(error))
