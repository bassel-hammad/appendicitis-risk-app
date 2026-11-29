# 🏥 Appendicitis Risk Prediction System

A clinical decision support application for predicting appendicitis risk in pediatric patients, built as a final project for the **Biomedical Data Analytics** course at Cairo University — Faculty of Engineering.

**🔗 Live demo:** [appendicitis-risk-app on Streamlit Cloud](https://appendicitis-risk-app-gktv6pvmewqtugermmpkuc.streamlit.app/)

---

## 📋 Project Overview

Appendicitis is one of the most common causes of acute abdominal pain in children, and delayed or missed diagnosis can lead to serious complications. This application assists medical staff in assessing appendicitis risk by analyzing clinical and laboratory data and providing an explainable risk prediction.

### The app answers three clinical questions:
- **Is this patient at risk of appendicitis?**
- **How confident is the model, and why?**
- **How does this patient compare to others in a batch?**

---

## 🎯 Features

| Feature                 | Description                                                                             |
|-------------------------|-----------------------------------------------------------------------------------------|
| **Patient Input Form**  | Enter clinical signs, lab results, and ultrasound findings                              |
| **Risk Dashboard**      | Gauge chart, risk level (Low / Moderate / High / Critical), and clinical recommendation |
| **SHAP Explainability** | Bar chart showing which features drove the prediction                                   |
| **Batch Analysis**      | Upload a CSV of multiple patients and get a ranked risk table                           |
| **CSV Export**          | Download batch results for record-keeping                                               |

---

## 🗂️ Project Structure

Repository root (run all commands from here):
```
appendicitis-risk-app/
├── .streamlit/
│   └── config.toml               # App theme (Medical blue & white)
├── requirements.txt              # Pinned runtime dependencies (used by Streamlit Cloud)
├── requirements-dev.txt          # + training and notebook dependencies
├── README.md
└── appendicitis-risk-app/        # project code, shown below
```

Project code (`appendicitis-risk-app/appendicitis-risk-app/`):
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
│   ├── ablation_extra.py         # Ultrasound-only / drop-one-group ablation (CV)
│   ├── us_performed_check.py     # With vs without US_Performed (CV)
│   ├── appendicitis_pipeline.pkl # Saved pipeline (imputation + encoding + XGBoost)
│   └── feature_names.pkl         # Raw input column names the model uses (34)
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
│   └── model_evaluation.ipynb    # 5-fold CV: model comparison, feature-group ablation, missing data
│
├── results/
│   ├── cv_summary.csv            # Mean ± std per model (34 production features)
│   ├── cv_folds.csv              # Per-fold scores
│   ├── ablation_summary.csv      # Mean ± std per feature set (34 production features)
│   ├── ablation_folds.csv        # Per-fold ablation scores
│   ├── ablation_extra.csv        # Ultrasound only / drop-one-group ablation
│   ├── us_performed_check.csv    # With vs without US_Performed
│   ├── *_46.csv                  # The same four files from the earlier 46-feature run
│   ├── missing_by_feature.csv    # Missing % per feature, overall and by diagnosis
│   ├── missing_threshold_summary.csv  # Mean ± std per missing-% threshold
│   └── missing_threshold_folds.csv    # Per-fold threshold scores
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
- Removed unusable columns: `Lymph_Nodes_Location` and `Gynecological_Findings` (sparse free text), `Segmented_Neutrophils` (93% missing, redundant with `Neutrophil_Percentage`)
- 80/20 stratified train/test split **before** any imputation or encoding
- Dropped the **12 features missing in more than 50% of training patients** (sparse ultrasound findings such as `Appendicolith`, `Target_Sign`, `Perfusion`) — cross-validation showed they add nothing; see [Missing data](#missing-data). This leaves **34 features**.
- One scikit-learn `Pipeline`, fitted on the training split only:

| Column group     | Missing values      | Encoding                                                                                |
|------------------|---------------------|-----------------------------------------------------------------------------------------|
| Numeric (15)     | Training median     | —                                                                                       |
| Yes/no, Sex (14) | Most frequent value | `no`=0, `yes`=1 / `female`=0, `male`=1                                                  |
| Ordered (4)      | Most frequent value | Explicit order: urine tests `no < + < ++ < +++`, Peritonitis `no < local < generalized` |
| Nominal: `Stool` | Most frequent value | One-hot                                                                                 |

- The app sends raw values (`"yes"`, `"local"`, `12.5`) and leaves unknowns as NaN; the saved pipeline does the rest, so training and the app always encode the same way.

### 2. Model
- **Algorithm:** XGBoost Classifier
- **Parameters:** 200 estimators, max depth 5, learning rate 0.05
- **Why XGBoost:** best average AUC, recall and precision of the candidates in cross-validation, winning 4 of 5 paired folds against both logistic regression and random forest (the margin over random forest is small); the native-NaN variant was rejected because missingness was tied to the diagnosis (see [Model Evaluation](#-model-evaluation-cross-validation))

### 3. Results

**Primary — stratified 5-fold cross-validation on the 624 training patients** (production model, 34 features; mean ± std across folds):

| Metric                   | Value           |
|--------------------------|-----------------|
| ROC-AUC                  | **0.97 ± 0.02** |
| Recall (Appendicitis)    | **0.92 ± 0.02** |
| Precision (Appendicitis) | **0.95 ± 0.02** |

*Secondary — single held-out test split (156 patients):* accuracy 94%, ROC-AUC 0.98, recall 97%, precision 94% (3 missed appendicitis cases, 6 false alarms). A single split of this size can come out a little lucky, which is why the cross-validated numbers lead.

### 4. Explainability
- **SHAP (SHapley Additive exPlanations)** explains every individual prediction
- Top predictors (mean |SHAP| on the training data): `Appendix_Diameter`, `Appendix_on_US`, `Peritonitis`, `CRP`, `WBC_Count`

---

## 🚀 How to Run

### Prerequisites
- Python 3.11+ (3.13 recommended — the version used for development and deployment)
- Git (optional)

### Step 1 — Clone or download the project
```bash
git clone https://github.com/bassel-hammad/appendicitis-risk-app.git
cd appendicitis-risk-app
```
> Run all following steps from this **repository root** — the same folder Streamlit Community Cloud runs from, and where the app theme (`.streamlit/config.toml`) is picked up. File paths in the code are relative to the code itself, so the app also works from other folders, just without the theme.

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
# App + training + notebooks
pip install -r requirements-dev.txt

# or: app only (what Streamlit Cloud installs)
pip install -r requirements.txt
```
> `requirements.txt` uses `xgboost-cpu` — the same library and `import xgboost`, without the bundled GPU code (5.6 MB instead of 132 MB). Don't install it on top of an environment that already has `xgboost`: run `pip uninstall xgboost` first, since both packages write to the same `xgboost` folder.

### Step 4 — Train the model
> Skip this step if `appendicitis-risk-app/model/appendicitis_pipeline.pkl` already exists (it is committed).
```bash
python appendicitis-risk-app/model/train.py
```

Expected output (abridged):
```
Fetching dataset...
Split done. Train: (624, 46), Test: (156, 46)
Using 34 of 46 features (dropped 12 with >50% missing: ...)
Model trained successfully
...
ROC-AUC Score: 0.9793
Pipeline saved to model/appendicitis_pipeline.pkl
```

### Step 5 — Run the app
```bash
streamlit run appendicitis-risk-app/app/main.py
```

Open your browser at **http://localhost:8501**

---

## ☁️ Deploy to Streamlit Community Cloud

The repository is set up so Community Cloud finds everything: `requirements.txt` and `.streamlit/config.toml` sit at the repository root, and the app loads its model files relative to the code. No secrets are needed, and the trained pipeline is committed, so nothing is trained on the server.

1. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
2. Click **Create app** → **"Yup, I have an app"** and fill in:

| Field                              | Value                                 |
|------------------------------------|---------------------------------------|
| Repository                         | `bassel-hammad/appendicitis-risk-app` |
| Branch                             | `main`                                |
| Main file path                     | `appendicitis-risk-app/app/main.py`   |
| App URL                            | optional custom subdomain             |
| Advanced settings → Python version | **3.13** (Cloud's default is 3.12)    |
| Advanced settings → Secrets        | leave empty                           |

3. Click **Deploy**. The first build installs the dependencies and takes a few minutes; later pushes to `main` redeploy automatically.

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

To try it right away, upload `appendicitis-risk-app/data/sample_patients.csv` (10 synthetic patients covering Low → Critical).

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
- Preprocessing steps with clinical justification: leakage removal, split-first imputation and encoding, the 50% missing-data rule
- Training the production pipeline — checked to give identical predictions to the saved model the app uses
- Evaluation: cross-validation first, then the test split (confusion matrix, ROC curve)
- SHAP feature importance plots
- Summary with limitations

It imports the project's own `model/preprocess.py`, so it always describes the same model as the app. The deeper analysis — model comparison, feature-group ablation, missing-data thresholds and decision thresholds — is in `notebooks/model_evaluation.ipynb` (see [Model Evaluation](#-model-evaluation-cross-validation)).

---

## 🔬 Model Evaluation (Cross-Validation)

`notebooks/model_evaluation.ipynb` compares four models with **stratified 5-fold cross-validation on the training split only** (the test set is untouched). Every model uses the same `build_pipeline()` as production and the same five folds.

> Parts 1 and 2 use the **34 production features**. An earlier run on all 46 features (before the [missing-data step](#missing-data)) is kept in `results/*_46.csv`; it gave the same ranking and ablation pattern.

| Model                                 | ROC-AUC           | Recall            | Precision         |
|---------------------------------------|-------------------|-------------------|-------------------|
| Logistic regression (scaled)          | 0.949 ± 0.022     | 0.895 ± 0.041     | 0.902 ± 0.025     |
| Random forest                         | 0.961 ± 0.019     | 0.914 ± 0.026     | 0.929 ± 0.029     |
| **XGBoost + imputation (production)** | **0.967 ± 0.016** | **0.924 ± 0.023** | **0.947 ± 0.020** |
| XGBoost, native NaN handling          | 0.985 ± 0.009     | 0.951 ± 0.023     | 0.972 ± 0.022     |

Mean ± std across folds; recall and precision for the appendicitis class at a 0.5 threshold.

**Why production stays on XGBoost + imputation:** the native-NaN variant scores higher (+0.017 AUC), but in this dataset *whether a value is missing* is tied to the diagnosis (e.g. `Ipsilateral_Rebound_Tenderness` is almost never missing for non-appendicitis patients but missing for 35% of appendicitis patients) — a recording artifact that won't hold in the app, where a blank means "not asked". The gap did not shrink when the 12 sparse columns were dropped, so it comes from columns production still uses. In paired folds, XGBoost beats logistic regression in 4 of 5 (+0.018 AUC) and random forest in 4 of 5 (+0.006 AUC — smaller than one fold's std, so XGBoost is only slightly ahead of random forest).

Results are saved in `results/cv_summary.csv` (mean/std per model) and `results/cv_folds.csv` (per-fold scores).

### Feature-group ablation

Part 2 of the same notebook trains the production setup (XGBoost + imputation) on nested feature sets, each adding one block, scored on the same five folds.

| Feature set                                    | Columns | ROC-AUC           | Recall            |
|------------------------------------------------|---------|-------------------|-------------------|
| (1) Labs only (blood + urine)                  | 11      | 0.740 ± 0.052     | 0.759 ± 0.044     |
| (2) + clinical signs, PAS, demographics        | 29      | 0.785 ± 0.050     | 0.792 ± 0.031     |
| (3) + Alvarado score (= all except ultrasound) | 30      | 0.789 ± 0.057     | 0.786 ± 0.034     |
| (4) + ultrasound (= all production features)   | 34      | **0.967 ± 0.016** | **0.924 ± 0.023** |

Sets (1)–(3) contain no ultrasound columns, so they are identical to the 46-feature run; set (4) adds the 4 production ultrasound columns (`US_Performed`, `Appendix_on_US`, `Appendix_Diameter`, `Free_Fluids`).

- **Ultrasound carries most of the signal:** +0.18 AUC, better in all 5 folds — the same as with all 16 ultrasound columns, so these 4 carry essentially all of it. Without it the model misses about 1 in 5 appendicitis cases. Part of this may be incorporation bias (ultrasound likely informed some diagnoses), so treat it as an upper bound.
- **Alvarado adds nothing** (+0.004 ± 0.010 AUC) once its eight ingredients are already features.
- **Labs alone are not enough** (0.74 AUC): CRP and white cell count rise with almost any inflammation.
- **Takeaway:** the model is a decision-support layer *on top of* ultrasound, not a replacement. For a patient without ultrasound, the production model imputes "typical" ultrasound findings, which look like appendicitis — a dedicated no-ultrasound model (set 3) would be the honest choice there.

Results are saved in `results/ablation_summary.csv` and `results/ablation_folds.csv`.

#### Ultrasound only and drop-one-group

The nested design credits each block only for what it adds in one fixed order, and feature groups share information. Two other views, same setup and folds (`model/ablation_extra.py`, notebook section 12b):

| Feature set                                    | Columns | ROC-AUC           | Recall            |
|------------------------------------------------|---------|-------------------|-------------------|
| (5) Ultrasound only                            | 4       | 0.911 ± 0.032     | 0.811 ± 0.049     |
| (6) All except ultrasound (= set 3)            | 30      | 0.789 ± 0.057     | 0.786 ± 0.034     |
| (7) All except labs                            | 23      | 0.957 ± 0.017     | 0.900 ± 0.037     |
| (4) All production features                    | 34      | **0.967 ± 0.016** | **0.924 ± 0.023** |

- **Ultrasound alone is strong but not enough:** 0.911 AUC — far above labs + clinical signs (0.789), but below the full model, and it misses more than twice as many appendicitis cases (recall 0.811 vs 0.924). The groups are complementary.
- **Dropping the labs costs only 0.010 AUC**, within noise: once clinical signs and ultrasound are available, their information overlaps. Labs still matter before a scan.
- Ultrasound-only results are subject to the same incorporation bias as the full model.

Results are saved in `results/ablation_extra.csv`.

#### Does `US_Performed` leak the diagnosis?

Whether an ultrasound was done is a clinician's decision made before the diagnosis, so it could act as a process variable — like the informative missingness rejected in Part 1. Unlike a blank field, though, "no ultrasound done" is a known state that means the same in the app as in training, so the question is whether the model *depends* on it (`model/us_performed_check.py`, notebook section 12d):

| Feature set                            | Columns | ROC-AUC       | Recall        | Paired AUC diff |
|----------------------------------------|---------|---------------|---------------|-----------------|
| All production features (reference)    | 34      | 0.967 ± 0.016 | 0.924 ± 0.023 |                 |
| All without `US_Performed`             | 33      | 0.969 ± 0.014 | 0.919 ± 0.021 | +0.001 ± 0.003  |
| Ultrasound only (reference)            | 4       | 0.911 ± 0.032 | 0.811 ± 0.049 |                 |
| Ultrasound only without `US_Performed` | 3       | 0.908 ± 0.030 | 0.808 ± 0.048 | −0.003 ± 0.003  |

- **No proxy for the diagnosis:** almost every child was scanned (97.8% with appendicitis vs 98.0% without).
- **The model doesn't depend on it:** removing it changes AUC by +0.001, within noise — consistent with its low SHAP rank (23); its higher XGBoost gain rank (9) comes from a few rare splits. It stays in the model.
- `Appendix_Diameter` is missing for 98% of children whose appendix was not seen, so its missingness is explained by `Appendix_on_US`, which the model already has.
- **Data limitations (data not changed):** two data-entry contradictions (a diameter recorded with no or unknown ultrasound), and an ambiguous `Appendix_on_US = no` for 10 unscanned children ("not seen" vs "nobody looked").

Results are saved in `results/us_performed_check.csv`.

### Missing data

Part 3 of the notebook looks at how much is missing per feature (`results/missing_by_feature.csv`) and tests "drop features above X% missing" rules on the same five folds:

| Variant                                 | Features | ROC-AUC           | Recall            | Precision         | Removed                           |
|-----------------------------------------|----------|-------------------|-------------------|-------------------|-----------------------------------|
| (a) All features                        | 46       | 0.970 ± 0.014     | 0.927 ± 0.018     | 0.953 ± 0.025     | —                                 |
| **(b) Drop > 50% missing (production)** | **34**   | **0.967 ± 0.016** | **0.924 ± 0.023** | **0.947 ± 0.020** | 12 sparse ultrasound findings     |
| (c) Drop > 30% missing                  | 33       | 0.875 ± 0.042     | 0.854 ± 0.015     | 0.813 ± 0.039     | the same 12 + `Appendix_Diameter` |

- **The 12 sparse findings add nothing** (−0.003 AUC, well within noise) **and were a source of bias.** They were 67–95% imputed, mostly with an *abnormal* finding — radiologists record a finding when it is present, so "yes" was the most frequent recorded value. In the model "yes" largely meant "not recorded", and 10 of the 12 were never asked on the form. Production now uses the **34-feature model (b)**. On the untouched test set it matches the 46-feature model: AUC 0.979 vs 0.982, with identical accuracy, recall and precision.
- **A missing-% threshold doesn't know which features matter.** The 30% rule removes only one more column, `Appendix_Diameter`, and costs −0.094 AUC (worse in all 5 folds). The diameter is missing for a clinical reason (only measured when the appendix is seen) and is the strongest predictor.
- **Not fixed by this:** sparse records still look sick — see *Warning for sparse records* under Next Steps.

Results are saved in `results/missing_threshold_summary.csv` and `results/missing_threshold_folds.csv`. To re-run everything, open the notebook with the `.venv` kernel and **Run All** (~2–3 minutes, fixed seeds).

---

## 🧭 Next Steps

- **Calibration and threshold selection.** The app shows a probability and maps it to Low / Moderate / High / Critical with hand-picked cut-offs (0.30 / 0.60 / 0.85). Next: use out-of-fold predictions from the same 5 folds to draw a reliability diagram and compute the Brier score, then choose cut-offs from clinical targets — e.g. ≥ 99% recall above "Low" (a rule-out band) and ≥ 95% recall for "High or above" — and report the resulting recall and precision at each cut-off, with one final check on the untouched test set.

  **First look (analysis only; the app is unchanged):** out-of-fold predictions of the production model for the 624 training patients (370 appendicitis, 254 healthy), from `notebooks/model_evaluation.ipynb`, Part 4 (`results/threshold_table.csv`):

  | Threshold               | Recall | Precision | Missed per 100 appendicitis | False alarms per 100 healthy |
  |-------------------------|--------|-----------|-----------------------------|------------------------------|
  | 0.5 (used so far)       | 0.924  | 0.947     | 7.6                         | 7.5                          |
  | 0.4                     | 0.927  | 0.930     | 7.3                         | 10.2                         |
  | 0.3 (app's Low cut-off) | 0.941  | 0.909     | 5.9                         | 13.8                         |
  | 0.2                     | 0.946  | 0.864     | 5.4                         | 21.7                         |
  | 0.186 (95% recall)      | 0.951  | 0.861     | 4.9                         | 22.4                         |

  Lowering the threshold from 0.5 to 0.186 catches 10 more of 370 cases but adds 38 false alarms — most missed cases score below 10%, so a lower cut-off can't reach them. At the app's 0.30 boundary, 22 of 370 appendicitis patients (5.9%) would be shown as **Low**, so Low is not a safe rule-out. The 95% row is chosen on the same predictions, so its recall is optimistic.
- **Lab-only model.** The ablation shows the full model relies on ultrasound; where imaging isn't available, the production model fills in "typical" ultrasound findings, which look like appendicitis. A dedicated reduced-input model (labs only, or everything except ultrasound) would give an honest estimate in that setting — at a known cost (0.74 and 0.79 AUC in cross-validation), so it would suit triage ("who needs imaging?") rather than diagnosis.
- **External validation.** All data comes from a single children's hospital in Regensburg, Germany. Before any clinical use, the model should be tested on patients from another hospital and a later time period, where referral patterns, ultrasound practice and how missing values are recorded may differ.
- **Warning for sparse records.** Blank values are filled with the training median / most frequent value, i.e. the "typical" training patient — who has appendicitis. A completely empty record therefore scores **Critical (88.5%)**. This comes from the core columns (a blank "appendix seen on ultrasound" becomes "yes", a blank diameter becomes the median 7.65 mm), so dropping the sparse findings did not fix it. The app should count how many inputs were left blank and show a "too much missing data — interpret with caution" warning above a threshold, instead of presenting the score as if it were fully informed.

---

## ⚠️ Disclaimer

This application is a **proof-of-concept screening tool** developed for academic purposes. It is not validated for clinical use and should not replace professional medical judgment or diagnosis.


