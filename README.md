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
│   ├── preprocess.py             # Data loading, cleaning, encoding
│   ├── train.py                  # Model training & evaluation
│   ├── appendicitis_model.pkl    # Saved trained XGBoost model
│   └── feature_names.pkl         # Saved feature column names
│
├── utils/
│   ├── predictor.py              # Model inference logic
│   └── shap_explainer.py         # SHAP value computation & plot
│
├── notebooks/
│   └── exploration.ipynb         # Full EDA, training & evaluation walkthrough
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
- Removed **data leakage columns** (post-diagnosis outcomes: `Length_of_Stay`, `Perforation`, `Appendicular_Abscess`, etc.)
- Label encoded binary and categorical features
- Median imputation for missing numeric values
- 80/20 stratified train/test split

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
| Precision (Appendicitis) | **93%** |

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
git clone https://github.com/your-username/appendicitis-risk-app.git
cd appendicitis-risk-app
```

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
> Skip this step if `model/appendicitis_model.pkl` already exists.
```bash
python model/train.py
```

Expected output:
```
Fetching dataset...
✅ Preprocessing done. Train: (624, 48), Test: (156, 48)
✅ Model trained successfully
   ROC-AUC Score: 0.9802
✅ Model saved to model/appendicitis_model.pkl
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
3. Fill in patient rows (use `0` for unknown values)
4. Upload the filled CSV and click **Run Batch Prediction**
5. Download the results CSV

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

---

## ⚠️ Disclaimer

This application is a **proof-of-concept screening tool** developed for academic purposes. It is not validated for clinical use and should not replace professional medical judgment or diagnosis.

---

## 👤 Author

**Bassel** — Biomedical Engineering, Cairo University  
Final Year Project — Biomedical Data Analytics, Spring 2026
