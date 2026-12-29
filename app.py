"""NASTr ChimeraX Studio — Streamlit application entry point."""
import streamlit as st
from config import APP_NAME, APP_SUBTITLE
from ui import render_app

st.set_page_config(
    page_title=f"{APP_NAME} | {APP_SUBTITLE}",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_app()
