import streamlit as st

st.set_page_config(
    page_title="Appendicitis Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1a73e8, #0d47a1);
        padding: 20px 30px;
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .info-card {
        background: #f0f4ff;
        border-left: 4px solid #1a73e8;
        padding: 15px 20px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .disclaimer {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 15px 20px;
        border-radius: 5px;
        margin-top: 20px;
    }
</style>

<div class="main-header">
    <h1 style="margin:0">🏥 Appendicitis Risk Prediction System</h1>
    <p style="margin:5px 0 0 0; opacity:0.9">Clinical Decision Support for Pediatric Patients</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">📋 <b>Page 1 — Patient Input:</b> Enter the patient's clinical and lab data</div>
<div class="info-card">📊 <b>Page 2 — Risk Dashboard:</b> View predicted risk level and SHAP explanation</div>
<div class="info-card">📁 <b>Page 3 — Batch Analysis:</b> Upload a CSV to assess multiple patients at once</div>

<div class="disclaimer">
⚠️ <b>Disclaimer:</b> This tool is a proof-of-concept screening aid only. 
It is not a substitute for clinical judgment or professional medical diagnosis.
</div>
""", unsafe_allow_html=True)