"""
Extra feature-group ablation (complements Part 2 of notebooks/model_evaluation.ipynb).

Runs the production setup (XGBoost + imputation, build_pipeline(columns=...)) on three
more feature sets, with the same 624 training patients and the same stratified 5 folds:
    ultrasound only / everything except ultrasound / everything except labs
Saves mean ± std ROC-AUC and recall to results/ablation_extra.csv. The test set is not used.

Run from the project root:   python model/ablation_extra.py
"""
import os
import sys
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import FEATURE_COLS, build_pipeline, load_and_split, production_columns

warnings.filterwarnings("ignore", category=UserWarning)

# Same group lists as the notebook's Part 2 (the notebook checks they still match)
GROUPS = {
    "Labs": ["WBC_Count", "Neutrophil_Percentage", "Neutrophilia", "RBC_Count", "Hemoglobin", "RDW",
             "Thrombocyte_Count", "CRP", "Ketones_in_Urine", "RBC_in_Urine", "WBC_in_Urine"],
    "Clinical": ["Body_Temperature", "Migratory_Pain", "Lower_Right_Abd_Pain",
                 "Contralateral_Rebound_Tenderness", "Ipsilateral_Rebound_Tenderness", "Coughing_Pain",
                 "Psoas_Sign", "Peritonitis", "Nausea", "Loss_of_Appetite", "Dysuria", "Stool"],
    "PAS": ["Paedriatic_Appendicitis_Score"],
    "Alvarado": ["Alvarado_Score"],
    "Demographics": ["Age", "Sex", "Height", "Weight", "BMI"],
    "Ultrasound": ["US_Performed", "Appendix_on_US", "Appendix_Diameter", "Free_Fluids",
                   "Appendix_Wall_Layers", "Target_Sign", "Appendicolith", "Perfusion",
                   "Surrounding_Tissue_Reaction", "Pathological_Lymph_Nodes", "Bowel_Wall_Thickening",
                   "Conglomerate_of_Bowel_Loops", "Ileus", "Coprostasis", "Meteorism", "Enteritis"],
}
grouped = [c for cols in GROUPS.values() for c in cols]
assert len(grouped) == len(set(grouped)) and set(grouped) == set(FEATURE_COLS), "grouping mismatch"


def main():
    X_train, _, y_train, _ = load_and_split()          # test split is ignored
    PROD = production_columns(X_train)                  # the 34 production features

    def without(group):
        return [c for c in PROD if c not in GROUPS[group]]

    feature_sets = {
        "(5) Ultrasound only"            : [c for c in PROD if c in GROUPS["Ultrasound"]],
        "(6) All except ultrasound"      : without("Ultrasound"),
        "(7) All except labs"            : without("Labs"),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # same folds as the notebook
    scoring = {"ROC-AUC": "roc_auc", "Recall": "recall"}

    rows = []
    for name, cols in feature_sets.items():
        scores = cross_validate(build_pipeline(columns=cols), X_train, y_train,
                                cv=cv, scoring=scoring)
        row = {"Feature set": name, "Columns": len(cols)}
        for m in scoring:
            s = pd.Series(scores[f"test_{m}"])
            row[f"{m} mean"] = s.mean()
            row[f"{m} std"] = s.std()              # sample std (ddof=1), same as the notebook
            row[m] = f"{s.mean():.3f} ± {s.std():.3f}"
        for m in scoring:
            for k, v in enumerate(scores[f"test_{m}"], 1):
                row[f"{m} fold {k}"] = v           # kept so the notebook can verify / pair folds
        row["Column list"] = "; ".join(cols)
        rows.append(row)

    out = pd.DataFrame(rows).set_index("Feature set")
    os.makedirs("results", exist_ok=True)
    out.round(4).to_csv("results/ablation_extra.csv")
    print(out[["Columns", "ROC-AUC", "Recall"]].to_string())
    print("\nSaved results/ablation_extra.csv")


if __name__ == "__main__":
    main()
