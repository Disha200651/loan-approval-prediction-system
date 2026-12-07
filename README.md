<div align="center">

# CreditLens AI

**Human-in-the-Loop Loan Eligibility, SHAP Explainability & Fairness Decision-Support System**

[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-5.1-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipelines-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-0284C7?style=for-the-badge)](https://shap.readthedocs.io/)
[![Chart.js](https://img.shields.io/badge/Chart.js-Analytics-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

*Calibrated repayment scoring in INR (`₹`), per-applicant SHAP explanations, post-hoc Disparate Impact fairness auditing, business-cost simulation, and bulk CSV underwriting.*

</div>

---

## Overview

**CreditLens AI** is a full-stack, human-in-the-loop loan underwriting decision-support web application built for Indian retail lending workflows (INR `₹` and Indian numbering conventions). Rather than automating credit denials, it equips loan officers with calibrated risk probabilities, amortizing EMI and Debt-to-Income (DTI) calculations in `₹`, plain-English SHAP factor breakdowns, business-cost simulation, and post-hoc demographic bias audits, while keeping final approval authority with a human officer.

---

## Dashboard Preview

> *Tip: Upload your dashboard screenshots into `docs/screenshots/` on GitHub so they render automatically below.*

### 1. Underwriting Evaluation, Calibrated Score & SHAP Drivers
![Underwriting Evaluation and SHAP Output](docs/screenshots/underwriting_output.png)

### 2. Model Evaluation, ROC Curves & Global Feature Importance
![Model Metrics, ROC Curves and Feature Importance](docs/screenshots/model_evaluation.png)

### 3. Fairness Audit, Business Cost Simulator & Bulk CSV Decision Log
![Fairness Audit, Cost Simulator and Decision Audit Log](docs/screenshots/fairness_and_audit_log.png)

---

## Core Capabilities

| Module | What It Does |
| :--- | :--- |
| **Underwriting & EMI Engine** | Computes combined monthly income (`₹`), loan principal from thousands (`Loan_Amount * 1000`), monthly amortizing EMI (`9%` p.a. default with `r == 0` guard), **EMI-to-Income Ratio**, and **True DTI** (including existing monthly obligations). |
| **Calibrated Multi-Model ML** | Trains **Logistic Regression**, **Decision Tree**, and **Random Forest** (`class_weight="balanced"`) wrapped in `CalibratedClassifierCV` (sigmoid/Platt scaling) and maps calibrated probabilities into **Favorable** (`>= 70%`), **Moderate / Needs Review** (`40%–70%`), and **High Risk** (`< 40%`) bands. |
| **Per-Applicant SHAP Explainability** | Uses `shap.TreeExplainer` (with deterministic fallback) to identify which features pushed an individual score **UP** or **DOWN**, translating them into color-coded, plain-language bullets with impact strength (`strong`, `moderate`, `slight`) and a **"Why `<band>`?"** summary. |
| **Fairness & Bias Auditing** | Excludes `Gender` from model training features to prevent direct splitting on gender, audits group approval rates via the **Disparate Impact Ratio** (`80%` / `0.80` rule) before and after threshold mitigation, and extends checks to **Marital Status**, **Education**, and **Property Area**. |
| **Model & Business Cost Evaluation** | Displays Precision, Recall, F1-Score, ROC-AUC, 5-fold Stratified CV (`mean ± std`), confusion matrices, and an interactive **Business Cost Simulator** comparing False Approval vs. False Rejection costs (`₹k`). |
| **Bulk CSV Scoring & Audit Trail** | Provides a downloadable sample CSV template, bulk batch scoring up to 250 applicants per upload, officer authentication, inline officer decisions (`Approve Loan`, `Reject Loan`, `Keep Pending`) with justification notes, and CSV audit export. |

---

## Architecture & Train/Serve Parity

```text
  loan_data.csv / Web Form / Bulk CSV
                  │
                  ▼
   ┌─────────────────────────────┐
   │  underwriter/ml_engine/     │
   │  features.py (Single Source │  ◄── Prevents train/serve feature skew
   │  of Truth: EMI, DTI, Ratios)│
   └──────────────┬──────────────┘
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
  Offline Training     Live Inference
  (train_pipeline.py)  (Django views.py)
   • ColumnTransformer  • Calibrated predict_proba
   • 5-Fold Stratified  • Three-band risk routing
   • Platt Calibration  • Local SHAP explanations
   • Fairness Audit     • SQLite + CSV Audit Log
```

---

## Project Structure

```text
loan-approval-prediction-system/
├── creditlens_core/
│   ├── settings.py                 # Django configuration, auth redirects & Asia/Kolkata timezone
│   ├── urls.py                     # Dashboard, auth, officer decision, bulk CSV & export routes
│   └── wsgi.py
├── underwriter/
│   ├── ml_engine/
│   │   ├── data/
│   │   │   └── loan_data.csv       # Training dataset
│   │   ├── artifacts/
│   │   │   ├── loan_models.joblib  # Calibrated models, raw pipelines & SHAP explainer
│   │   │   └── model_audit_report.json
│   │   ├── features.py             # Shared amortizing EMI & feature engineering pipeline
│   │   └── train_pipeline.py       # Training, calibration, CV, ROC, SHAP & fairness audit
│   ├── templates/
│   │   ├── registration/
│   │   │   ├── login.html
│   │   │   └── register.html
│   │   └── underwriter/
│   │       └── dashboard.html      # Glassmorphic dashboard & Chart.js visualizations
│   ├── models.py                   # LoanApplication schema (scores, DTI, SHAP & officer notes)
│   └── views.py                    # Single/bulk scoring, INR formatting, SHAP & CSV export
├── manage.py
├── LICENSE
└── README.md
```

---

## Quickstart (Local Setup)

**1. Clone the repository and activate a virtual environment**

```powershell
git clone https://github.com/Disha200651/loan-approval-prediction-system.git
cd loan-approval-prediction-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**2. Install required packages**

```powershell
python -m pip install "django>=5.1,<5.2" pandas numpy scikit-learn joblib shap
```

**3. Run the ML training, calibration & fairness audit pipeline**

```powershell
python -m underwriter.ml_engine.train_pipeline
```

**4. Apply database migrations and launch the development server**

```powershell
python manage.py makemigrations
python manage.py migrate
python manage.py runserver
```

**5. Open the application**

Visit [http://127.0.0.1:8000/login/](http://127.0.0.1:8000/login/), register a loan officer account, and start evaluating single or bulk CSV loan applications.

---

## Governance & Disclaimer

CreditLens AI is a decision-support system built for educational and analytical demonstration purposes. Calibrated scores, SHAP explanations, and fairness metrics are advisory aids for human loan officers and must not be used as an autonomous credit approval or financial/legal decision engine.
