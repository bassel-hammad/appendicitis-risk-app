import streamlit as st
import sys
import os
import plotly.graph_objects as go

# ── Path fix so utils can be found ──────────────────────────────────
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from utils.predictor import predict
from utils.shap_explainer import get_shap_plot

st.set_page_config(page_title="Risk Dashboard", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .risk-card {
        padding: 25px 30px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #f0f4ff;
        border-left: 4px solid #1a73e8;
        padding: 15px 20px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .recommendation-box {
        background: #f0f4ff;
        border: 2px solid #1a73e8;
        border-radius: 10px;
        padding: 20px;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Risk Dashboard")

# ── Check if input exists ────────────────────────────────────────────
if "input_dict" not in st.session_state:
    st.warning("⚠️ No patient data found. Please fill in the **Patient Input** form first.")
    st.stop()

input_dict = st.session_state["input_dict"]

# ── Run prediction ───────────────────────────────────────────────────
with st.spinner("Analyzing patient data..."):
    result = predict(input_dict)

prob       = result["probability"]
risk_level = result["risk_level"]
color      = result["color"]
rec        = result["recommendation"]

# ── Risk color mapping ───────────────────────────────────────────────
color_map = {
    "Low"      : "#28a745",
    "Moderate" : "#fd7e14",
    "High"     : "#dc3545",
    "Critical" : "#7b0000"
}
bg_map = {
    "Low"      : "#d4edda",
    "Moderate" : "#fff3cd",
    "High"     : "#f8d7da",
    "Critical" : "#f5c0c0"
}
hex_color = color_map[risk_level]
bg_color  = bg_map[risk_level]

# ── Layout ───────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1.6])

with col1:
    # Risk level card
    st.markdown(f"""
    <div class="risk-card" style="background:{bg_color}; border: 2px solid {hex_color}">
        <h2 style="color:{hex_color}; margin:0">⚠️ {risk_level} Risk</h2>
        <h1 style="color:{hex_color}; font-size:3rem; margin:10px 0">{prob}%</h1>
        <p style="color:#555; margin:0">Probability of Appendicitis</p>
    </div>
    """, unsafe_allow_html=True)

    # Gauge chart
    fig_gauge = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = prob,
        number= {"suffix": "%", "font": {"size": 28}},
        gauge = {
            "axis"  : {"range": [0, 100]},
            "bar"   : {"color": hex_color},
            "steps" : [
                {"range": [0,  30],  "color": "#d4edda"},
                {"range": [30, 60],  "color": "#fff3cd"},
                {"range": [60, 85],  "color": "#f8d7da"},
                {"range": [85, 100], "color": "#f5c0c0"},
            ],
            "threshold": {
                "line" : {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": prob
            }
        },
        title = {"text": "Appendicitis Risk Score"}
    ))
    fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Recommendation
    st.markdown(f"""
    <div class="recommendation-box">
        <b>🩺 Clinical Recommendation</b><br><br>
        {rec}
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.subheader("🔍 What Drove This Prediction?")
    st.caption("Red bars increase appendicitis risk · Green bars decrease it")

    with st.spinner("Computing SHAP values..."):
        fig_shap = get_shap_plot(input_dict)
    st.plotly_chart(fig_shap, use_container_width=True)

    st.divider()
    st.subheader("📋 Submitted Patient Data")
    import pandas as pd
    display_df = pd.DataFrame(
        input_dict.items(),
        columns=["Feature", "Value"]
    )
    st.dataframe(display_df, use_container_width=True, height=300)