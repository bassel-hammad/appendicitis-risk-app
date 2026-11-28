import streamlit as st
import sys
import os

# ── Path fix so utils can be found ──────────────────────────────────
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from utils.dashboard import render_patient_dashboard

st.set_page_config(page_title="Risk Dashboard", page_icon="📊", layout="wide")

st.title("📊 Risk Dashboard")

# ── Check if input exists ────────────────────────────────────────────
if "input_dict" not in st.session_state:
    st.warning("⚠️ No patient data found. Please fill in the **Patient Input** form first.")
    st.stop()

input_dict = st.session_state["input_dict"]

render_patient_dashboard(input_dict)
