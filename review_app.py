import streamlit as st

from app.review.ui import render_review_app


st.set_page_config(page_title="NDTiQ Human Review", layout="wide")
render_review_app()
