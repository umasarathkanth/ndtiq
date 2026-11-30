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
from app.source_viewer import render_source_viewer
from app.validation.types import BoundingBox, SourceReference

VALUE_STATUSES = ("present", "illegible", "not_present", "not_applicable")
VALUE_STATUS_LABELS = {
    "present": "Present and readable",
    "illegible": "Present but unreadable",
    "not_present": "Not present in the report",
    "not_applicable": "Not applicable",
}


def render_app() -> None:
    st.title("NDTiQ — Ground Truth Annotation")
    st.caption(
        "Read the original report and transcribe independently. "
        "This workflow does not load OCR or extraction suggestions."
    )
    st.info(
        "Open and read the original report, then enter each label and value "
        "exactly as shown. "
        "Add one field for each piece of information, including items not detected "
        "by software. Do not guess missing or unreadable values. For those cases, "
        "turn on 'Value needs special handling?' and choose the matching status. "
        "Complete annotations without using extraction predictions as a reference."
    )
    st.caption(
        'Example only: report label "Date of Examination" -> value "27.07.2025". '
        "These example values are not prefilled ground truth."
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

    selected_filename = st.selectbox(
        "Original report",
        filenames,
        help="Choose the source document you are reading. Only the original is shown.",
    )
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
    preview_column, annotation_column = st.columns([1, 1.25], gap="large")
    with preview_column:
        with st.container(border=True):
            st.subheader("1. Original report")
            st.caption("Keep this source open while transcribing.")
            page_number = st.selectbox(
                "Inspect report page",
                options=[page.page_number for page in source.pages],
                format_func=lambda value: f"Page {value} of {len(source.pages)}",
                key=f"annotation_view_page_{source.document_id}",
            )
            page = source.pages[page_number - 1]
            st.caption("Use the preview controls to zoom and pan the report.")
            render_source_viewer(
                page,
                alt_text=f"{source.filename}, page {page.page_number}",
            )

    with annotation_column:
        with st.container(border=True):
            st.subheader("2. Ground-truth fields")
            st.caption(
                "Enter the wording from the report. Field labels are the headings "
                "printed beside or above the information."
            )
            field_drafts = list(st.session_state["annotation_fields"])
            if not field_drafts:
                st.caption(
                    "No fields added yet. Select Add another field below to begin."
                )

            for index, field_draft in enumerate(field_drafts, start=1):
                field_id = field_draft["ground_truth_field_id"]
                _initialize_field_state(field_id, page_count=len(source.pages))
                with st.container(border=True):
                    header_columns = st.columns([3, 1])
                    with header_columns[0]:
                        st.markdown(f"**Field {index}**")
                    with header_columns[1]:
                        if st.button(
                            "Remove field",
                            key=_key(field_id, "remove"),
                            help="Remove this unsaved field if it was added by mistake.",
                        ):
                            _remove_field_state(field_id)
                            st.rerun()

                    st.text_input(
                        "Field label (required)",
                        placeholder="e.g., Date of Examination",
                        help=(
                            "The heading or name printed in the report, for example "
                            "'Date of Examination'. This example is not prefilled."
                        ),
                        key=_key(field_id, "label"),
                    )

                    special_handling = st.checkbox(
                        "Value needs special handling?",
                        help=(
                            "Leave off for the normal case: a readable value is "
                            "automatically marked Present."
                        ),
                        key=_key(field_id, "special_handling"),
                    )
                    status = "present"
                    if special_handling:
                        status = st.selectbox(
                            "Value status",
                            VALUE_STATUSES,
                            format_func=lambda value: VALUE_STATUS_LABELS[value],
                            help=(
                                "Choose the existing status that describes this "
                                "field's value."
                            ),
                            key=_key(field_id, "value_status"),
                        )

                    if status == "present":
                        st.text_area(
                            "Ground-truth value (required)",
                            placeholder="e.g., 27.07.2025",
                            help=(
                                "Enter the actual value printed beside or under the "
                                "label. Do not correct, infer, or normalize it."
                            ),
                            key=_key(field_id, "ground_truth_value"),
                        )
                    else:
                        st.caption(
                            "No value will be stored for this status. Do not enter a "
                            "guess for missing or unreadable text."
                        )

                    repeated_label = st.checkbox(
                        "This label appears more than once",
                        help=(
                            "Only turn this on for repeated labels; occurrence "
                            "details will then be available."
                        ),
                        key=_key(field_id, "repeated_label"),
                    )
                    if repeated_label:
                        st.number_input(
                            "Occurrence (required for repeated labels)",
                            min_value=1,
                            step=1,
                            help=(
                                "Count matching labels from top to bottom, then "
                                "left to right. Use 2 for the second occurrence."
                            ),
                            key=_key(field_id, "occurrence"),
                        )

                    include_source_reference = st.checkbox(
                        "Add source reference (optional)",
                        help=(
                            "Optionally identify the page and location. A reference "
                            "can help with repeated-label alignment during evaluation."
                        ),
                        key=_key(field_id, "include_source_reference"),
                    )
                    if include_source_reference:
                        field_page_number = st.selectbox(
                            "Page where this information appears",
                            options=[item.page_number for item in source.pages],
                            format_func=lambda value: f"Page {value}",
                            help="Select the page containing this field.",
                            key=_key(field_id, "source_page"),
                        )
                        with st.expander("Optional source context and precise location"):
                            st.text_input(
                                "Location or context (optional)",
                                placeholder="e.g., results table, second row",
                                help=(
                                    "Describe where the label/value appears if it "
                                    "would help another reviewer find it."
                                ),
                                key=_key(field_id, "source_note"),
                            )
                            include_bbox = st.checkbox(
                                "Add precise pixel coordinates (optional)",
                                help=(
                                    "Use only if you need to mark an exact rectangle "
                                    "around this information."
                                ),
                                key=_key(field_id, "include_bbox"),
                            )

                        if include_bbox:
                            field_page = source.pages[field_page_number - 1]
                            st.caption(
                                "Coordinates are measured in pixels from the top-left "
                                f"of this page ({field_page.width_px} × "
                                f"{field_page.height_px})."
                            )
                            bbox_columns = st.columns(4)
                            x_key = _key(field_id, "x")
                            y_key = _key(field_id, "y")
                            with bbox_columns[0]:
                                x = st.number_input(
                                    "Left",
                                    min_value=0,
                                    max_value=field_page.width_px - 1,
                                    step=1,
                                    key=x_key,
                                )
                            with bbox_columns[1]:
                                y = st.number_input(
                                    "Top",
                                    min_value=0,
                                    max_value=field_page.height_px - 1,
                                    step=1,
                                    key=y_key,
                                )
                            with bbox_columns[2]:
                                st.number_input(
                                    "Width",
                                    min_value=1,
                                    max_value=field_page.width_px - x,
                                    step=1,
                                    key=_key(field_id, "width"),
                                )
                            with bbox_columns[3]:
                                st.number_input(
                                    "Height",
                                    min_value=1,
                                    max_value=field_page.height_px - y,
                                    step=1,
                                    key=_key(field_id, "height"),
                                )

            st.divider()
            st.subheader("3. Save your annotation")
            st.caption(
                "Add all fields before finalizing. Finalized records are validated "
                "and saved as a new immutable revision."
            )
            controls = st.columns([1, 1])
            with controls[0]:
                if st.button(
                    "Add another field",
                    help="Add a blank field for another item in the report.",
                ):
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
    status = (
        st.session_state[_key(field_id, "value_status")]
        if st.session_state[_key(field_id, "special_handling")]
        else "present"
    )
    value = st.session_state.get(_key(field_id, "ground_truth_value"), "")
    if status == "present":
        if not value.strip():
            raise ValueError(
                "A Present field needs a ground-truth value. Enter the value or "
                "choose special handling and a different status."
            )
        ground_truth_value = value
    else:
        ground_truth_value = None

    source_ref = None
    if st.session_state[_key(field_id, "include_source_reference")]:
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
            page_number=st.session_state[_key(field_id, "source_page")],
            bounding_box=bbox,
            note=note.strip() or None,
        )
    return store.create_field(
        label_transcription=st.session_state[_key(field_id, "label")].strip() or None,
        field_key=None,
        ground_truth_value=ground_truth_value,
        value_status=status,
        occurrence=(
            st.session_state[_key(field_id, "occurrence")]
            if st.session_state[_key(field_id, "repeated_label")]
            else 1
        ),
        source_ref=source_ref,
    )


def _initialize_field_state(field_id: str, page_count: int) -> None:
    legacy_value_status = st.session_state.get(
        _key(field_id, "value_status"),
        "present",
    )
    has_legacy_source_reference = any(
        _key(field_id, name) in st.session_state
        for name in ("source_page", "source_note", "include_bbox")
    )
    defaults = {
        "label": "",
        "value_status": "present",
        "special_handling": legacy_value_status != "present",
        "ground_truth_value": "",
        "source_page": 1,
        "include_source_reference": has_legacy_source_reference,
        "include_bbox": False,
        "repeated_label": False,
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
