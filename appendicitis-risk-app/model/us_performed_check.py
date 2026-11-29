"""
Does US_Performed (was an ultrasound done?) leak the diagnosis as a process variable?
Model check for section 12d of notebooks/model_evaluation.ipynb.

Production setup (XGBoost + imputation, build_pipeline(columns=...)), the 624 training
patients, the same stratified 5 folds. Four runs:
    reference: all 34 production features / ultrasound only (4)
    new:       34 without US_Performed (33) / ultrasound only without US_Performed (3)
The two reference runs are re-done here so every row has per-fold AUCs on the same folds
(the notebook checks they equal the existing results). Saves results/us_performed_check.csv.
The test set is not used.

Run from the project root:   python model/us_performed_check.py
"""
import os
import sys
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import build_pipeline, load_and_split, production_columns
from ablation_extra import GROUPS          # same group lists as the extra ablation

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    X_train, _, y_train, _ = load_and_split()          # test split is ignored
    PROD = production_columns(X_train)                  # the 34 production features
    us = [c for c in PROD if c in GROUPS["Ultrasound"]]

    feature_sets = {
        "All 34 features (reference)"           : PROD,
        "All without US_Performed"               : [c for c in PROD if c != "US_Performed"],
        "Ultrasound only (reference)"            : us,
        "Ultrasound only without US_Performed"   : [c for c in us if c != "US_Performed"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # same folds as the notebook
    scoring = {"ROC-AUC": "roc_auc", "Recall": "recall"}

    rows = []
    for name, cols in feature_sets.items():
        scores = cross_validate(build_pipeline(columns=cols), X_train, y_train, cv=cv, scoring=scoring)
        row = {"Feature set": name, "Columns": len(cols)}
        for m in scoring:
            s = pd.Series(scores[f"test_{m}"])
            row[f"{m} mean"] = s.mean()
            row[f"{m} std"] = s.std()              # sample std (ddof=1), same as the notebook
            row[m] = f"{s.mean():.3f} ± {s.std():.3f}"
        for k, v in enumerate(scores["test_ROC-AUC"], 1):
            row[f"AUC fold {k}"] = v
        for k, v in enumerate(scores["test_Recall"], 1):
            row[f"Recall fold {k}"] = v
        row["Column list"] = "; ".join(cols)
        rows.append(row)

    out = pd.DataFrame(rows).set_index("Feature set")
    os.makedirs("results", exist_ok=True)
    out.round(4).to_csv("results/us_performed_check.csv")
    print(out[["Columns", "ROC-AUC", "Recall"] + [f"AUC fold {k}" for k in range(1, 6)]].round(3).to_string())
    print("\nSaved results/us_performed_check.csv")


if __name__ == "__main__":
    main()
