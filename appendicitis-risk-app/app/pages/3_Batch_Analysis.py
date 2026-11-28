import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from utils.predictor import predict, feature_names
from utils.dashboard import render_patient_dashboard

st.set_page_config(page_title="Batch Analysis", page_icon="📁", layout="wide")

st.markdown("""
<style>
    .header-box {
        background: linear-gradient(90deg, #1a73e8, #0d47a1);
        padding: 20px 30px;
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .info-box {
        background: #f0f4ff;
        border-left: 4px solid #1a73e8;
        padding: 15px 20px;
        border-radius: 5px;
        margin-bottom: 20px;
    }
</style>

<div class="header-box">
    <h2 style="margin:0">📁 Batch Patient Analysis</h2>
    <p style="margin:5px 0 0 0; opacity:0.9">Upload a CSV file to assess multiple patients at once</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    📌 Upload a CSV where each row is a patient. The columns must match the model's 
    expected features. A risk score will be generated for each patient and results 
    can be downloaded as a CSV.
</div>
""", unsafe_allow_html=True)

# ── Template download ────────────────────────────────────────────────
template_df   = pd.DataFrame(columns=feature_names)

st.download_button(
    label     = "⬇️ Download CSV Template",
    data      = template_df.to_csv(index=False),
    file_name = "patient_template.csv",
    mime      = "text/csv"
)

st.divider()

# ── File upload ──────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload Patient CSV", type=["csv"])

# Results are kept in session_state: every widget interaction (e.g. picking a
# patient below) re-runs this script, and on that re-run the button counts as
# "not clicked". Without session_state the results would disappear.
# They are tied to the uploaded file, so a new file clears old results.
if uploaded_file is None or st.session_state.get("batch", {}).get("file_id") != uploaded_file.file_id:
    st.session_state.pop("batch", None)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader(f"📋 Loaded {len(df)} patients")
    st.dataframe(df.head(), use_container_width=True)

    if st.button("🔍 Run Batch Prediction", use_container_width=True):
        with st.spinner("Analyzing all patients..."):
            results = []
            for _, row in df.iterrows():
                input_dict = row.to_dict()
                result     = predict(input_dict)
                results.append({
                    "Risk_Level"      : result["risk_level"],
                    "Probability_%"   : result["probability"],
                    "Recommendation"  : result["recommendation"]
                })

            results_df = pd.concat([df.reset_index(drop=True),
                                    pd.DataFrame(results)], axis=1)

        st.session_state["batch"] = {
            "file_id"    : uploaded_file.file_id,
            "patients"   : df.reset_index(drop=True),
            "results_df" : results_df,
        }

if "batch" in st.session_state:
    patients   = st.session_state["batch"]["patients"]
    results_df = st.session_state["batch"]["results_df"]

    st.success(f"✅ Predictions complete for {len(results_df)} patients")

    # ── Color code risk column ───────────────────────────────────────
    def color_risk(val):
        colors = {
            "Low"      : "background-color: #d4edda",
            "Moderate" : "background-color: #fff3cd",
            "High"     : "background-color: #f8d7da",
            "Critical" : "background-color: #f5c0c0"
        }
        return colors.get(val, "")

    styled = results_df.style.map(color_risk, subset=["Risk_Level"])
    st.dataframe(styled, use_container_width=True)

    # ── Summary stats ────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Risk Distribution")
    col1, col2, col3, col4 = st.columns(4)
    counts = results_df["Risk_Level"].value_counts()

    col1.metric("🟢 Low Risk",      counts.get("Low",      0))
    col2.metric("🟡 Moderate Risk", counts.get("Moderate", 0))
    col3.metric("🔴 High Risk",     counts.get("High",     0))
    col4.metric("🚨 Critical Risk", counts.get("Critical", 0))

    # ── Download results ─────────────────────────────────────────────
    st.divider()
    st.download_button(
        label     = "⬇️ Download Results CSV",
        data      = results_df.to_csv(index=False),
        file_name = "appendicitis_risk_results.csv",
        mime      = "text/csv"
    )

    # ── Per-patient dashboard ────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Patient Detail")

    def patient_label(i):
        row = results_df.iloc[i]
        return f"Patient {i + 1} — {row['Risk_Level']} ({row['Probability_%']}%)"

    selected = st.selectbox(
        "Choose a patient",
        options     = list(range(len(patients))),   # upload order
        format_func = patient_label,
    )
    render_patient_dashboard(patients.iloc[selected].to_dict())
