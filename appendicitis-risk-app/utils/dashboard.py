"""
The per-patient risk dashboard, shared by the Risk Dashboard page (form patient)
and the Batch Analysis page (patient chosen from the uploaded CSV).
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.predictor import predict, feature_names
from utils.shap_explainer import get_shap_plot

DASHBOARD_CSS = """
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
"""

# ── Risk color mapping ───────────────────────────────────────────────
COLOR_MAP = {
    "Low"      : "#28a745",
    "Moderate" : "#fd7e14",
    "High"     : "#dc3545",
    "Critical" : "#7b0000"
}
BG_MAP = {
    "Low"      : "#d4edda",
    "Moderate" : "#fff3cd",
    "High"     : "#f8d7da",
    "Critical" : "#f5c0c0"
}


def render_patient_dashboard(input_dict: dict):
    """Risk card, gauge, recommendation, SHAP chart and data table for one patient."""
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

    # ── Run prediction ───────────────────────────────────────────────
    with st.spinner("Analyzing patient data..."):
        result = predict(input_dict)

    prob       = result["probability"]
    risk_level = result["risk_level"]
    rec        = result["recommendation"]
    hex_color  = COLOR_MAP[risk_level]
    bg_color   = BG_MAP[risk_level]

    # ── Layout ───────────────────────────────────────────────────────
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
        # One row per feature the model uses (extra CSV columns are ignored by the
        # model, so they're not shown). Values as text: the column mixes words and
        # numbers, which the table widget can't store as one type.
        values = [input_dict.get(f) for f in feature_names]
        display_df = pd.DataFrame({
            "Feature": feature_names,
            "Value"  : ["not entered" if v is None or pd.isna(v) else str(v) for v in values],
        })
        st.dataframe(display_df, use_container_width=True, height=300)
