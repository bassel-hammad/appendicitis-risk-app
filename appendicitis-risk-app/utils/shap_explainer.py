import shap
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Streamlit

from utils.predictor import pipeline, to_frame

# ── Split the pipeline: SHAP explains only the XGBoost step ──────────
preprocess    = pipeline[:-1]                        # impute + encode
explainer     = shap.TreeExplainer(pipeline[-1])     # XGBoost model
encoded_names = preprocess.get_feature_names_out()  # 52 columns the model sees

def get_shap_plot(input_dict: dict):
    """
    Takes input dict from UI, returns a matplotlib figure
    showing top 10 features that drove the prediction.
    """
    # ── 1. Raw input → the encoded columns the model actually sees ───
    encoded = preprocess.transform(to_frame(input_dict))

    # ── 2. Compute SHAP values (log-odds units) ──────────────────────
    shap_values = explainer.shap_values(encoded)

    # ── 3. Build feature importance dataframe ────────────────────────
    importance_df = pd.DataFrame({
        "Feature" : encoded_names,
        "SHAP"    : shap_values[0]
    })

    # Sort by absolute impact, take top 10
    importance_df["Abs"] = importance_df["SHAP"].abs()
    importance_df = importance_df.sort_values("Abs", ascending=False).head(10)
    importance_df = importance_df.sort_values("SHAP")

    # ── 4. Plot ──────────────────────────────────────────────────────
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in importance_df["SHAP"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(importance_df["Feature"], importance_df["SHAP"], color=colors)

    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP Value (impact on appendicitis risk)")
    ax.set_title("Top 10 Features Driving This Prediction")

    # Add value labels
    for bar, val in zip(bars, importance_df["SHAP"]):
        ax.text(
            val + (0.002 if val >= 0 else -0.002),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8
        )

    plt.tight_layout()
    return fig