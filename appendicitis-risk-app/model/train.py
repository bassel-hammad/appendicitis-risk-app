from preprocess import load_and_preprocess
import joblib
import os
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

def train():
    # ── 1. Load processed data ───────────────────────────────────────
    X_train, X_test, y_train, y_test = load_and_preprocess()

    # ── 2. Train XGBoost ─────────────────────────────────────────────
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # ── 3. Evaluate ──────────────────────────────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("✅ Model trained successfully\n")
    print(classification_report(y_test, y_pred,
          target_names=["No Appendicitis", "Appendicitis"]))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    # ── 4. Save model ────────────────────────────────────────────────
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/appendicitis_model.pkl")
    print("\n✅ Model saved to model/appendicitis_model.pkl")

if __name__ == "__main__":
    train()