import streamlit as st

from app.annotation.ui import render_app


st.set_page_config(page_title="NDTiQ Ground Truth", layout="wide")
render_app()
