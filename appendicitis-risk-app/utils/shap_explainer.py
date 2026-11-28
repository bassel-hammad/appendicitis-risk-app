import shap
import pandas as pd
import plotly.graph_objects as go

from utils.predictor import pipeline, to_frame

# ── Split the pipeline: SHAP explains only the XGBoost step ──────────
preprocess    = pipeline[:-1]                        # impute + encode
explainer     = shap.TreeExplainer(pipeline[-1])     # XGBoost model
encoded_names = preprocess.get_feature_names_out()  # 52 columns the model sees

def get_shap_plot(input_dict: dict) -> go.Figure:
    """
    Takes input dict from UI, returns a Plotly figure
    showing top 10 features that drove the prediction.

    Plotly (not matplotlib) so the chart is sent inside the page as data:
    no separate image download that can go missing, and no figures left open.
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

    # Sort by absolute impact, take top 10 (largest ends up at the top)
    importance_df["Abs"] = importance_df["SHAP"].abs()
    importance_df = importance_df.sort_values("Abs", ascending=False).head(10)
    importance_df = importance_df.sort_values("SHAP")

    # What the user entered for each feature ("not entered" = imputed)
    def entered(feature):
        value = input_dict.get(feature)
        return "not entered" if value is None or pd.isna(value) else value
    importance_df["Entered"] = importance_df["Feature"].map(entered)

    # ── 4. Plot ──────────────────────────────────────────────────────
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in importance_df["SHAP"]]

    fig = go.Figure(go.Bar(
        x             = importance_df["SHAP"],
        y             = importance_df["Feature"],
        orientation   = "h",
        marker_color  = colors,
        text          = [f"{v:+.3f}" for v in importance_df["SHAP"]],
        textposition  = "outside",
        customdata    = importance_df["Entered"],
        hovertemplate = "<b>%{y}</b><br>SHAP: %{x:+.3f}<br>Entered: %{customdata}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(
        title  = "Top 10 Features Driving This Prediction",
        xaxis_title = "SHAP value (impact on appendicitis risk, log-odds)",
        height = 420,
        margin = dict(t=50, b=40, l=10, r=40),
        showlegend = False,
    )
    # Leave room so the outside labels aren't clipped
    span = importance_df["SHAP"].abs().max()
    fig.update_xaxes(range=[min(importance_df["SHAP"].min(), 0) - 0.25 * span,
                            max(importance_df["SHAP"].max(), 0) + 0.25 * span])
    return fig
