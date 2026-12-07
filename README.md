# CreditLens AI — Loan Eligibility, SHAP Explainability & Fairness Decision-Support System

**CreditLens AI** is a full-stack, human-in-the-loop loan underwriting decision-support application built with **Django**, **Scikit-Learn**, **SHAP**, and **Chart.js** for the Indian lending context (INR `₹` and Indian numbering formatting). Rather than automating credit denials, it provides calibrated repayment probabilities, local SHAP explanations, business-cost simulation, post-hoc demographic fairness audits, bulk CSV batch scoring, and officer decision logging.

---

## Key Features

- **Human-in-the-Loop Underwriting Workflow:** Authenticated loan officers evaluate single applications or bulk CSV batches, record final underwriting decisions (`Approve Loan`, `Reject Loan`, `Keep Pending`), add justification notes, and export complete audit logs to CSV.
- **Shared Train/Serve Feature Engineering (`features.py`):** A single feature-engineering module powers both model training and live Django inference to prevent train/serve skew. Computes combined monthly income, loan principal from thousands (`Loan_Amount * 1000`), monthly amortizing EMI (`9%` p.a. default, handling `r == 0`), EMI-to-Income ratio, and True Debt-to-Income (DTI) including existing monthly obligations.
- **Multi-Model Training, Calibration & Evaluation:** Trains **Logistic Regression**, **Decision Tree**, and **Random Forest** pipelines (`class_weight="balanced"`) with probability calibration (`CalibratedClassifierCV` using sigmoid/Platt scaling), stratified cross-validation (`mean ± std`), ROC curves with AUC scores, confusion matrices, and an interactive **Business Cost Simulator** (`FP` vs. `FN` cost weights).
- **Three-Band Decision Support:** Maps calibrated probabilities into **Favorable** (`>= 70%`), **Moderate / Needs Review** (`40%–70%`), and **High Risk** (`< 40%`) bands alongside calibration notes and stale-result warnings when form inputs change.
- **Global & Per-Prediction SHAP Explainability:** Combines global Random Forest feature importance with per-applicant SHAP explanations (`TreeExplainer` with deterministic fallback) rendered in plain language with impact strength (`strong`, `moderate`, `slight`) and a **"Why `<band>`?"** summary.
- **Post-Hoc Fairness & Bias Auditing:** Excludes `Gender` from model training features to avoid direct splitting on gender while auditing group approval rates and the **Disparate Impact Ratio** (`80%` / `0.80` rule) before and after threshold mitigation, plus extended audits across **Marital Status**, **Education**, and **Property Area**.
- **Bulk CSV Upload & Sample Template:** Includes a downloadable sample CSV template and batch CSV upload endpoint to score multiple applicants at once and record them in the officer audit table.

---

## Tech Stack

- **Backend & Auth:** Python, Django, SQLite
- **Machine Learning & Explainability:** pandas, NumPy, scikit-learn (`Pipeline`, `ColumnTransformer`, `CalibratedClassifierCV`, `StratifiedKFold`, `roc_auc_score`), SHAP (`TreeExplainer`), joblib
- **Frontend & Visualization:** HTML5, CSS3 (glassmorphic UI), Vanilla JavaScript, Chart.js

---

## Project Structure

```text
CreditLens_AI/
├── creditlens_core/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── underwriter/
│   ├── ml_engine/
│   │   ├── data/
│   │   │   └── loan_data.csv
│   │   ├── artifacts/          # Generated model bundle & JSON audit report
│   │   ├── features.py         # Shared EMI & feature engineering logic
│   │   └── train_pipeline.py   # Training, calibration, CV, SHAP & fairness audit
│   ├── templates/
│   │   ├── registration/
│   │   │   ├── login.html
│   │   │   └── register.html
│   │   └── underwriter/
│   │       └── dashboard.html
│   ├── models.py
│   ├── views.py
│   └── urls.py
├── manage.py
└── README.md