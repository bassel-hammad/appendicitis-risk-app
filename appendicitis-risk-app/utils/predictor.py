from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ── Load the fitted pipeline and raw column names once at import time ─
# The pipeline holds everything learned from the training split:
# medians/modes for missing values, category encodings, and the XGBoost model.
# Paths are relative to this file, so the app runs from any working directory
# (Streamlit Community Cloud runs from the repository root).
MODEL_DIR     = Path(__file__).resolve().parent.parent / "model"
pipeline      = joblib.load(MODEL_DIR / "appendicitis_pipeline.pkl")
feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")

# Numeric columns, as the pipeline itself was configured
NUMERIC_COLS = pipeline.named_steps["preprocess"].transformers_[0][2]


def to_frame(input_dict: dict) -> pd.DataFrame:
    """
    Turn one patient's raw values into a one-row DataFrame in the
    training column order. Missing features stay NaN, so the pipeline
    fills them with the training median / most frequent value.
    """
    df = pd.DataFrame([input_dict]).reindex(columns=feature_names)

    for col in feature_names:
        if col in NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")  # bad text -> NaN
        else:
            df[col] = df[col].astype(object)                   # categories as text
            df[col] = df[col].where(df[col].notna(), np.nan)   # None -> NaN, so the imputer sees it as missing
    return df


def predict(input_dict: dict) -> dict:
    """
    Takes a dictionary of raw feature values (e.g. "yes", "local", 12.5),
    returns risk level, probability, and raw prediction.
    """
    # ── 1. Build dataframe (missing stays NaN — no fillna(0)) ─────────
    input_df = to_frame(input_dict)

    # ── 2. Run the full pipeline: impute → encode → XGBoost ──────────
    prob      = pipeline.predict_proba(input_df)[0][1]  # P(appendicitis)
    predicted = int(prob >= 0.5)

    # ── 3. Map probability to risk level ────────────────────────────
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
        "predicted"      : predicted,
        "risk_level"     : risk_level,
        "color"          : color,
        "recommendation" : recommendation
    }
