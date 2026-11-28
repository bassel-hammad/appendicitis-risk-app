import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from xgboost import XGBClassifier

# ── Columns we never use ─────────────────────────────────────────────
DROP_COLS = [
    # Leakage: only known after diagnosis / treatment
    'Length_of_Stay', 'Perforation', 'Appendicular_Abscess', 'Abscess_Location',
    # Too sparse or unusable
    'Lymph_Nodes_Location',    # messy free text
    'Gynecological_Findings',  # free text in German, 97% missing
    'Segmented_Neutrophils',   # 93% missing, Neutrophil_Percentage covers it
]

# ── Numeric columns: fill missing with the training median ──────────
NUMERIC_COLS = [
    'Age', 'BMI', 'Height', 'Weight', 'Alvarado_Score',
    'Paedriatic_Appendicitis_Score', 'Appendix_Diameter', 'Body_Temperature',
    'WBC_Count', 'Neutrophil_Percentage', 'RBC_Count', 'Hemoglobin', 'RDW',
    'Thrombocyte_Count', 'CRP',
]

# ── Categorical columns with a meaningful order ──────────────────────
# The order is written out explicitly (never alphabetical):
# the first category becomes 0, the next 1, and so on.
YES_NO = ['no', 'yes']
URINE  = ['no', '+', '++', '+++']

ORDINAL_CATEGORIES = {
    'Sex'                              : ['female', 'male'],
    'Appendix_on_US'                   : YES_NO,
    'Migratory_Pain'                   : YES_NO,
    'Lower_Right_Abd_Pain'             : YES_NO,
    'Contralateral_Rebound_Tenderness' : YES_NO,
    'Coughing_Pain'                    : YES_NO,
    'Nausea'                           : YES_NO,
    'Loss_of_Appetite'                 : YES_NO,
    'Neutrophilia'                     : YES_NO,
    'Dysuria'                          : YES_NO,
    'Psoas_Sign'                       : YES_NO,
    'Ipsilateral_Rebound_Tenderness'   : YES_NO,
    'US_Performed'                     : YES_NO,
    'Free_Fluids'                      : YES_NO,
    'Target_Sign'                      : YES_NO,
    'Surrounding_Tissue_Reaction'      : YES_NO,
    'Pathological_Lymph_Nodes'         : YES_NO,
    'Bowel_Wall_Thickening'            : YES_NO,
    'Conglomerate_of_Bowel_Loops'      : YES_NO,
    'Ileus'                            : YES_NO,
    'Coprostasis'                      : YES_NO,
    'Meteorism'                        : YES_NO,
    'Enteritis'                        : YES_NO,
    'Ketones_in_Urine'                 : URINE,
    'RBC_in_Urine'                     : URINE,
    'WBC_in_Urine'                     : URINE,
    'Peritonitis'                      : ['no', 'local', 'generalized'],
    'Appendicolith'                    : ['no', 'suspected', 'yes'],
    'Appendix_Wall_Layers'             : ['intact', 'partially raised', 'raised', 'upset'],
}
ORDINAL_COLS = list(ORDINAL_CATEGORIES)

# ── Categorical columns with no natural order: one-hot encode ────────
NOMINAL_COLS = ['Stool', 'Perfusion']

FEATURE_COLS = NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS


def load_and_split():
    """Load the raw dataset and split it. No imputation or encoding here:
    that is learned by the pipeline from the training split only."""
    print("Fetching dataset...")
    data = fetch_ucirepo(id=938)
    X = data.data.features.drop(columns=DROP_COLS)
    y = data.data.targets['Diagnosis'].map({'appendicitis': 1, 'no appendicitis': 0})

    # Drop the 2 patients with no diagnosis
    mask = y.notna()
    X, y = X[mask].reset_index(drop=True), y[mask].astype(int).reset_index(drop=True)

    X = X[FEATURE_COLS]  # fixed column order

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split done. Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Class balance: {y.value_counts().to_dict()}")
    return X_train, X_test, y_train, y_test


def build_pipeline():
    """Imputation + encoding + XGBoost in one object."""
    numeric = SimpleImputer(strategy='median')

    ordinal = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OrdinalEncoder(
            categories=[ORDINAL_CATEGORIES[c] for c in ORDINAL_COLS],
            handle_unknown='use_encoded_value', unknown_value=np.nan,
        )),
    ])

    nominal = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocess = ColumnTransformer(
        [
            ('num', numeric, NUMERIC_COLS),
            ('ord', ordinal, ORDINAL_COLS),
            ('nom', nominal, NOMINAL_COLS),
        ],
        verbose_feature_names_out=False,  # keep names like "CRP", not "num__CRP"
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
    )

    return Pipeline([('preprocess', preprocess), ('model', model)])


if __name__ == "__main__":
    load_and_split()
