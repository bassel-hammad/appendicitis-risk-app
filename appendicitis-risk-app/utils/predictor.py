import joblib
import pandas as pd
import numpy as np

# ── Load model and feature names once at import time ────────────────
model         = joblib.load("model/appendicitis_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

def predict(input_dict: dict) -> dict:
    """
    Takes a dictionary of feature values from the UI,
    returns risk level, probability, and raw prediction.
    """
    # ── 1. Build dataframe in correct column order ───────────────────
    input_df = pd.DataFrame([input_dict], columns=feature_names)

    # ── 2. Fill any missing features with 0 ─────────────────────────
    input_df = input_df.fillna(0)

    # ── 3. Run inference ─────────────────────────────────────────────
    prob      = model.predict_proba(input_df)[0][1]  # P(appendicitis)
    predicted = model.predict(input_df)[0]

    # ── 4. Map probability to risk level ────────────────────────────
    if prob < 0.3:
        risk_level = "Low"
        color      = "green"
        recommendation = "Appendicitis unlikely. Monitor symptoms and reassess if pain worsens."
    elif prob < 0.6:
        risk_level = "Moderate"
        color      = "orange"
        recommendation = "Inconclusive. Consider repeat labs and close observation for 6–12 hours."
    elif prob < 0.85:
        risk_level = "High"
        color      = "red"
        recommendation = "High suspicion for appendicitis. Surgical consult recommended."
    else:
        risk_level = "Critical"
        color      = "darkred"
        recommendation = "Strong indicators for appendicitis. Immediate surgical evaluation required."

    return {
        "probability"    : round(float(prob) * 100, 1),
        "predicted"      : int(predicted),
        "risk_level"     : risk_level,
        "color"          : color,
        "recommendation" : recommendation
    }