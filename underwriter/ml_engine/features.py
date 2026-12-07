import numpy as np
import pandas as pd

ANNUAL_INTEREST_RATE = 9.0  # [1] Named constant: 9% p.a. default interest rate

FEATURE_COLS = [
    "Total_Income",
    "Loan_Amount",
    "Loan_Amount_Term",
    "Credit_History",
    "Loan_Income_Ratio",
    "Est_EMI_To_Income",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area",
]

NUM_FEATURES = [
    "Total_Income",
    "Loan_Amount",
    "Loan_Amount_Term",
    "Credit_History",
    "Loan_Income_Ratio",
    "Est_EMI_To_Income",
]

CAT_FEATURES = ["Married", "Education", "Self_Employed", "Property_Area"]


def calculate_emi(principal_inr: float, annual_rate_pct: float = ANNUAL_INTEREST_RATE, tenure_months: int = 360) -> float:
    """[1] Standard amortizing EMI formula with r == 0 edge-case handling."""
    n = max(int(tenure_months), 1)
    p = max(float(principal_inr), 0.0)
    r = float(annual_rate_pct) / 12.0 / 100.0
    if r == 0.0:
        return p / n
    factor = (1.0 + r) ** n
    return (p * r * factor) / (factor - 1.0)


def build_engineered_features(
    df: pd.DataFrame,
    annual_rate_pct: float = ANNUAL_INTEREST_RATE,
    loan_amount_median_fallback: float | None = None,
) -> pd.DataFrame:
    """[2] Single source of truth for feature engineering in both training and prediction."""
    out = pd.DataFrame(index=df.index)

    app_inc = pd.to_numeric(df.get("Applicant_Income", 0.0), errors="coerce").fillna(0.0)
    coapp_inc = pd.to_numeric(df.get("Coapplicant_Income", 0.0), errors="coerce").fillna(0.0)
    total_income = app_inc + coapp_inc

    loan_amt_raw = pd.to_numeric(df.get("Loan_Amount", np.nan), errors="coerce")
    if loan_amount_median_fallback is not None:
        med_val = float(loan_amount_median_fallback)
    else:
        med_series = loan_amt_raw.dropna()
        med_val = float(med_series.median()) if len(med_series) > 0 else 120.0

    loan_amt_for_calc = loan_amt_raw.fillna(med_val)
    principal_inr = loan_amt_for_calc * 1000.0  # [1] Loan_Amount is in thousands -> multiply by 1000

    loan_term_raw = pd.to_numeric(df.get("Loan_Amount_Term", 360), errors="coerce").fillna(360.0)
    loan_term = loan_term_raw.where(loan_term_raw > 0, 360.0).astype(int)

    cred_hist = pd.to_numeric(df.get("Credit_History", np.nan), errors="coerce")

    emi_series = pd.Series(
        [calculate_emi(p, annual_rate_pct, int(n)) for p, n in zip(principal_inr, loan_term)],
        index=df.index,
        dtype=float,
    )

    out["Total_Income"] = total_income
    out["Loan_Amount"] = loan_amt_raw
    out["Loan_Amount_Term"] = loan_term
    out["Credit_History"] = cred_hist
    out["Loan_Income_Ratio"] = principal_inr / (total_income * 12.0 + 1.0)
    out["Est_EMI_To_Income"] = emi_series / (total_income + 1.0)

    for col in CAT_FEATURES:
        if col in df.columns:
            out[col] = df[col].astype(str).replace({"nan": np.nan, "None": np.nan})
        else:
            out[col] = "Unknown"

    return out[FEATURE_COLS]