from preprocess import load_and_split, build_pipeline, FEATURE_COLS
import joblib
import os
from sklearn.metrics import classification_report, roc_auc_score


def train():
    # ── 1. Load raw data and split ───────────────────────────────────
    X_train, X_test, y_train, y_test = load_and_split()

    # ── 2. Fit the whole pipeline on the training split only ─────────
    # Medians, modes and encodings are learned here from X_train;
    # the test set is never seen during fitting.
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # ── 3. Evaluate on the untouched test split ──────────────────────
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("Model trained successfully\n")
    print(classification_report(y_test, y_pred, digits=3,
          target_names=["No Appendicitis", "Appendicitis"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    # ── 4. Save pipeline + raw input column names ────────────────────
    # Save next to this file, whatever the working directory is
    model_dir = os.path.dirname(os.path.abspath(__file__))
    joblib.dump(pipeline, os.path.join(model_dir, "appendicitis_pipeline.pkl"))
    joblib.dump(FEATURE_COLS, os.path.join(model_dir, "feature_names.pkl"))
    print("\nPipeline saved to model/appendicitis_pipeline.pkl")


if __name__ == "__main__":
    train()
