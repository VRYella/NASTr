"""NASTr Streamlit application entry point."""
import streamlit as st
from config import APP_NAME
from ui import render_app
st.set_page_config(page_title=f"{APP_NAME} | Nucleic Acid Structural Toolkit", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")
render_app()
