# 🏥 Appendicitis Risk Prediction System

A clinical decision support application for predicting appendicitis risk in pediatric patients, built as a final project for the **Biomedical Data Analytics** course at Cairo University — Faculty of Engineering.

---

## 📋 Project Overview

Appendicitis is one of the most common causes of acute abdominal pain in children, and delayed or missed diagnosis can lead to serious complications. This application assists medical staff in assessing appendicitis risk by analyzing clinical and laboratory data and providing an explainable risk prediction.

### The app answers three clinical questions:
- **Is this patient at risk of appendicitis?**
- **How confident is the model, and why?**
- **How does this patient compare to others in a batch?**

---

## 🎯 Features

| Feature | Description |
|---|---|
| **Patient Input Form** | Enter clinical signs, lab results, and ultrasound findings |
| **Risk Dashboard** | Gauge chart, risk level (Low / Moderate / High / Critical), and clinical recommendation |
| **SHAP Explainability** | Bar chart showing which features drove the prediction |
| **Batch Analysis** | Upload a CSV of multiple patients and get a ranked risk table |
| **CSV Export** | Download batch results for record-keeping |

---

## 🗂️ Project Structure

```
appendicitis-risk-app/
│
├── app/
│   ├── main.py                   # Streamlit entry point & homepage
│   └── pages/
│       ├── 1_Patient_Input.py    # Clinical data input form
│       ├── 2_Risk_Dashboard.py   # Prediction results & SHAP chart
│       └── 3_Batch_Analysis.py   # CSV batch prediction
│
├── model/
│   ├── preprocess.py             # Data loading, column groups, split, pipeline definition
│   ├── train.py                  # Pipeline training & evaluation
│   ├── appendicitis_pipeline.pkl # Saved pipeline (imputation + encoding + XGBoost)
│   └── feature_names.pkl         # Raw input column names (46)
│
├── data/
│   └── sample_patients.csv       # 10 synthetic patients for Batch Analysis
│
├── utils/
│   ├── predictor.py              # Model inference logic
│   └── shap_explainer.py         # SHAP value computation & plot
│
├── notebooks/
│   ├── exploration.ipynb         # Full EDA, training & evaluation walkthrough
│   └── model_evaluation.ipynb    # 5-fold CV: model comparison + feature-group ablation
│
├── results/
│   ├── cv_summary.csv            # Mean ± std per model
│   ├── cv_folds.csv              # Per-fold scores
│   ├── ablation_summary.csv      # Mean ± std per feature set
│   └── ablation_folds.csv        # Per-fold ablation scores
│
├── .streamlit/
│   └── config.toml               # App theme (Medical blue & white)
│
├── requirements.txt
└── README.md
```

---

## 🧠 Dataset

**Regensburg Pediatric Appendicitis Dataset**
- **Source:** UCI Machine Learning Repository (ID: 938)
- **Patients:** 782 pediatric patients (aged 0–18)
- **Features:** 53 clinical, laboratory, and ultrasound variables
- **Target:** Diagnosis (appendicitis vs. no appendicitis)
- **Loaded automatically** via `ucimlrepo` — no manual download required

---

## ⚙️ Machine Learning Pipeline

### 1. Preprocessing
- Removed **data leakage columns** (post-diagnosis outcomes: `Length_of_Stay`, `Perforation`, `Appendicular_Abscess`, `Abscess_Location`)
- Removed unusable columns: `Lymph_Nodes_Location` and `Gynecological_Findings` (sparse free text), `Segmented_Neutrophils` (93% missing)
- 80/20 stratified train/test split **before** any imputation or encoding
- One scikit-learn `Pipeline`, fitted on the training split only:

| Column group | Missing values | Encoding |
|---|---|---|
| Numeric (15) | Training median | — |
| Yes/no, Sex (23) | Most frequent value | `no`=0, `yes`=1 / `female`=0, `male`=1 |
| Ordered (6) | Most frequent value | Explicit order, e.g. urine `no < + < ++ < +++`, Peritonitis `no < local < generalized` |
| Nominal: `Stool`, `Perfusion` | Most frequent value | One-hot |

- The app sends raw values (`"yes"`, `"local"`, `12.5`) and leaves unknowns as NaN; the saved pipeline does the rest, so training and the app always encode the same way.

### 2. Model
- **Algorithm:** XGBoost Classifier
- **Parameters:** 200 estimators, max depth 5, learning rate 0.05
- **Why XGBoost:** Handles missing values natively, robust to class imbalance, compatible with SHAP

### 3. Results

| Metric | Value |
|---|---|
| Test Accuracy | **94%** |
| ROC-AUC Score | **0.98** |
| Recall (Appendicitis) | **97%** |
| Precision (Appendicitis) | **94%** |

Evaluated on a single held-out test set of 156 patients.

### 4. Explainability
- **SHAP (SHapley Additive exPlanations)** explains every individual prediction
- Top predictors: `Appendix_on_US`, `Appendix_Diameter`, `Peritonitis`, `CRP`, `Alvarado_Score`

---

## 🚀 How to Run

### Prerequisites
- Python 3.9+
- Git (optional)

### Step 1 — Clone or download the project
```bash
git clone https://github.com/bassel-hammad/appendicitis-risk-app.git
cd appendicitis-risk-app/appendicitis-risk-app
```
> The project lives in the inner `appendicitis-risk-app/` folder (the one containing `app/` and `model/`). Run all following steps from there — the code loads `model/*.pkl` with relative paths.

### Step 2 — Create and activate a virtual environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the model
> Skip this step if `model/appendicitis_pipeline.pkl` already exists.
```bash
python model/train.py
```

Expected output (abridged):
```
Fetching dataset...
Split done. Train: (624, 46), Test: (156, 46)
Model trained successfully
...
ROC-AUC Score: 0.9824
Pipeline saved to model/appendicitis_pipeline.pkl
```

### Step 5 — Run the app
```bash
streamlit run app/main.py
```

Open your browser at **http://localhost:8501**

---

## 📖 How to Use the App

### Single Patient Prediction
1. Go to **Patient Input** in the sidebar
2. Fill in the patient's demographic, clinical, and lab data
3. Click **Run Prediction**
4. Switch to **Risk Dashboard** to see the risk score, gauge chart, and SHAP explanation

### Batch Prediction
1. Go to **Batch Analysis**
2. Click **Download CSV Template** to get the correct format
3. Fill in patient rows with raw values (`yes`/`no`, `male`/`female`, `no`/`+`/`++`/`+++`, numbers). **Leave unknown values blank — don't use `0`.**
4. Upload the filled CSV and click **Run Batch Prediction**
5. Download the results CSV

To try it right away, upload `data/sample_patients.csv` (10 synthetic patients covering Low → Critical).

---

## 📓 Project Notebook

For a full walkthrough of the data analysis and modeling steps, open:
```
notebooks/exploration.ipynb
```

This notebook covers:
- Dataset overview and EDA
- Missing value analysis
- Feature distributions by diagnosis
- Preprocessing steps with clinical justification
- Model training and evaluation (confusion matrix, ROC curve)
- SHAP feature importance plots

> Note: the notebook reflects the original preprocessing (label encoding on the full dataset) and has not been updated to the pipeline above.

---

## 🔬 Model Evaluation (Cross-Validation)

`notebooks/model_evaluation.ipynb` compares four models with **stratified 5-fold cross-validation on the training split only** (the test set is untouched). Every model uses the same `build_pipeline()` as production and the same five folds.

| Model | ROC-AUC | Recall | Precision |
|---|---|---|---|
| Logistic regression (scaled) | 0.950 ± 0.023 | 0.886 ± 0.044 | 0.905 ± 0.027 |
| Random forest | 0.962 ± 0.017 | 0.911 ± 0.020 | 0.934 ± 0.015 |
| **XGBoost + imputation (production)** | **0.970 ± 0.014** | **0.927 ± 0.018** | **0.953 ± 0.025** |
| XGBoost, native NaN handling | 0.985 ± 0.008 | 0.951 ± 0.023 | 0.975 ± 0.020 |

Mean ± std across folds; recall and precision for the appendicitis class at a 0.5 threshold.

**Why production stays on XGBoost + imputation:** the native-NaN variant scores higher, but in this dataset *whether a value is missing* is tied to the diagnosis (e.g. `Ipsilateral_Rebound_Tenderness` is never missing for non-appendicitis patients but missing for 35% of appendicitis patients) — a recording artifact that won't hold in the app, where a blank means "not asked". XGBoost beats random forest in all 5 paired folds, and logistic regression in all 5.

Results are saved in `results/cv_summary.csv` (mean/std per model) and `results/cv_folds.csv` (per-fold scores).

### Feature-group ablation

Part 2 of the same notebook trains the production setup (XGBoost + imputation) on nested feature sets, each adding one block, scored on the same five folds.

| Feature set | Columns | ROC-AUC | Recall |
|---|---|---|---|
| (1) Labs only (blood + urine) | 11 | 0.740 ± 0.052 | 0.759 ± 0.044 |
| (2) + clinical signs, PAS, demographics | 29 | 0.785 ± 0.050 | 0.792 ± 0.031 |
| (3) + Alvarado score (= all except ultrasound) | 30 | 0.789 ± 0.057 | 0.786 ± 0.034 |
| (4) + ultrasound (= all features) | 46 | **0.970 ± 0.014** | **0.927 ± 0.018** |

- **Ultrasound carries most of the signal:** +0.18 AUC, better in all 5 folds. Without it the model misses about 1 in 5 appendicitis cases. Part of this may be incorporation bias (ultrasound likely informed some diagnoses), so treat it as an upper bound.
- **Alvarado adds nothing** (+0.004 ± 0.010 AUC) once its eight ingredients are already features.
- **Labs alone are not enough** (0.74 AUC): CRP and white cell count rise with almost any inflammation.
- **Takeaway:** the model is a decision-support layer *on top of* ultrasound, not a replacement. For a patient without ultrasound, the production model imputes "typical" ultrasound findings, which look like appendicitis — a dedicated no-ultrasound model (set 3) would be the honest choice there.

Results are saved in `results/ablation_summary.csv` and `results/ablation_folds.csv`. To re-run everything, open the notebook with the `.venv` kernel and **Run All** (~1–2 minutes, fixed seeds).

---

## ⚠️ Disclaimer

This application is a **proof-of-concept screening tool** developed for academic purposes. It is not validated for clinical use and should not replace professional medical judgment or diagnosis.


