import streamlit as st

from app.evaluation.ui import render_evaluation_app


st.set_page_config(page_title="NDTiQ Evaluation", layout="wide")
render_evaluation_app()
