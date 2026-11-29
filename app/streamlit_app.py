import streamlit as st

from app.annotation.ui import render_app as render_annotation_app
from app.evaluation.ui import render_evaluation_app
from app.processing_ui import render_processing_page
from app.review.ui import render_review_app

_PAGES = (
    "Document Processing",
    "Ground Truth Annotation",
    "Human Review",
    "Evaluation",
    "Export",
)


def render_unified_app() -> None:
    st.set_page_config(page_title="NDTiQ", layout="wide")
    st.title("NDTiQ — NDT Inspection Report Extraction")
    selected_page = st.sidebar.radio("Workflow", _PAGES, key="ndtiq_workflow_page")

    if selected_page != "Document Processing":
        st.session_state.pop("ndtiq_upload_result", None)

    if selected_page == "Document Processing":
        render_processing_page()
    elif selected_page == "Ground Truth Annotation":
        render_annotation_app()
    elif selected_page == "Human Review":
        render_review_app()
    elif selected_page == "Evaluation":
        render_evaluation_app()
    else:
        st.header("Export")
        st.info(
            "JSON and CSV export are planned. No export files are created by this page yet."
        )


render_unified_app()
