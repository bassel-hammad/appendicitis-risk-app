import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def load_and_preprocess():
    # ── 1. Load from UCI ────────────────────────────────────────────
    print("Fetching dataset...")
    regensburg = fetch_ucirepo(id=938)
    X = regensburg.data.features.copy()
    y = regensburg.data.targets.copy()

    # ── 2. Target — use Diagnosis only ──────────────────────────────
    # y has 3 columns: diagnosis, severity, management
    # We only predict diagnosis (appendicitis vs no appendicitis)
    target = y['Diagnosis'].copy()
    target = target.map({'appendicitis': 1, 'no appendicitis': 0})

    # ── 3. Drop leakage columns ─────────────────────────────────────
    leakage_cols = [
        'Length_of_Stay',
        'Perforation',
        'Appendicular_Abscess',
        'Abscess_Location',
        'Lymph_Nodes_Location'  # too sparse
    ]
    X.drop(columns=[c for c in leakage_cols if c in X.columns], inplace=True)

    # ── 4. Encode binary categorical columns ────────────────────────
    binary_cols = [
        'Sex', 'Migratory_Pain', 'Lower_Right_Abd_Pain',
        'Contralateral_Rebound_Tenderness', 'Coughing_Pain', 'Nausea',
        'Loss_of_Appetite', 'Neutrophilia', 'Dysuria', 'Stool',
        'Peritonitis', 'Psoas_Sign', 'Ipsilateral_Rebound_Tenderness',
        'US_Performed', 'Free_Fluids', 'Appendix_Wall_Layers',
        'Target_Sign', 'Appendicolith', 'Pathological_Lymph_Nodes',
        'Bowel_Wall_Thickening', 'Conglomerate_of_Bowel_Loops',
        'Ileus', 'Coprostasis', 'Meteorism', 'Enteritis',
        'Gynecological_Findings', 'Appendix_on_US'
    ]

    le = LabelEncoder()
    for col in binary_cols:
        if col in X.columns:
            # Fill NaN with mode before encoding
            X[col] = X[col].fillna(X[col].mode()[0])
            X[col] = le.fit_transform(X[col].astype(str))

    # ── 5. Handle remaining categoricals ────────────────────────────
    multi_cat_cols = ['Ketones_in_Urine', 'RBC_in_Urine', 'WBC_in_Urine',
                      'Perfusion', 'Surrounding_Tissue_Reaction']
    for col in multi_cat_cols:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].mode()[0])
            X[col] = le.fit_transform(X[col].astype(str))

    # ── 6. Fill missing values in numeric columns ────────────────────
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())

    # ── 7. Drop rows where target is NaN ────────────────────────────
    mask = target.notna()
    X = X[mask].reset_index(drop=True)
    target = target[mask].reset_index(drop=True)

    # ── 8. Train/test split ──────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.2, random_state=42, stratify=target
    )

    # Save feature names for later use in UI
    joblib.dump(X_train.columns.tolist(), "model/feature_names.pkl")

    print(f"✅ Preprocessing done.")
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"   Class balance: {target.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_and_preprocess()