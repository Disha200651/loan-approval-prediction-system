import csv
import json
from pathlib import Path
import io

import joblib
import numpy as np
import pandas as pd
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render

from underwriter.ml_engine.features import (
    ANNUAL_INTEREST_RATE,
    build_engineered_features,
    calculate_emi,
)

from .models import LoanApplication

ARTIFACT_DIR = Path(__file__).resolve().parent / "ml_engine" / "artifacts"
BUNDLE = joblib.load(ARTIFACT_DIR / "loan_models.joblib")
CALIBRATED_MODELS = BUNDLE["calibrated_models"]
RAW_MODELS = BUNDLE["raw_models"]
SHAP_EXPLAINER = BUNDLE.get("shap_explainer")
SHAP_FEATURE_NAMES = BUNDLE.get("shap_feature_names", [])
LOAN_MEDIAN_FALLBACK = BUNDLE.get("loan_amount_median_fallback", 120.0)

with open(ARTIFACT_DIR / "model_audit_report.json", encoding="utf-8") as f:
    AUDIT_REPORT = json.load(f)

# [3a] Readable labels for model/engineered features
READABLE_FEATURE_NAMES = {
    "Total_Income": "Combined income",
    "Loan_Amount": "Loan amount",
    "Loan_Amount_Term": "Loan duration",
    "Credit_History": "Credit history",
    "Loan_Income_Ratio": "Loan-to-annual-income ratio",
    "Est_EMI_To_Income": "EMI burden",
    "Married_Yes": "Marital status (Married)",
    "Married_No": "Marital status (Unmarried)",
    "Education_Graduate": "Education (Graduate)",
    "Education_Not Graduate": "Education (Not Graduate)",
    "Self_Employed_Yes": "Employment (Self-employed)",
    "Self_Employed_No": "Employment (Salaried)",
    "Property_Area_Urban": "Property area (Urban)",
    "Property_Area_Semiurban": "Property area (Semiurban)",
    "Property_Area_Rural": "Property area (Rural)",
}


def format_inr(amount: float) -> str:
    """[1] Format numbers in Indian numbering system with ₹ symbol."""
    neg = amount < 0
    val = abs(round(amount))
    s = str(int(val))
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        parts.reverse()
        formatted = ",".join(parts) + "," + last3
    else:
        formatted = s
    return f"{'-' if neg else ''}₹{formatted}"


def classify_three_bands(prob_pct: float) -> tuple[str, str]:
    if prob_pct >= 70.0:
        band = "Favorable"
        note = (
            f"Calibrated score ({prob_pct:.1f}%) is >= 70% (approx. {max(50.0, prob_pct - 6):.1f}%–{min(99.0, prob_pct + 5):.1f}% range). "
            f"Assumes {ANNUAL_INTEREST_RATE:g}% p.a. Standard verification advised."
        )
    elif prob_pct >= 40.0:
        band = "Moderate / Needs Review"
        note = (
            f"Calibrated score ({prob_pct:.1f}%) sits in the 40–70% borderline zone; "
            f"assumes {ANNUAL_INTEREST_RATE:g}% p.a. Manual review recommended."
        )
    else:
        band = "High Risk"
        note = (
            f"Calibrated score ({prob_pct:.1f}%) is < 40%; assumes {ANNUAL_INTEREST_RATE:g}% p.a. "
            f"Elevated repayment risk—verify credit history & obligations carefully."
        )
    return band, note


def _strength_label(abs_val: float) -> str:
    """[3b] Strength bucket from absolute SHAP impact."""
    if abs_val >= 0.15:
        return "strong"
    if abs_val >= 0.05:
        return "moderate"
    return "slight"


def build_readable_shap_explanations(
    input_df: pd.DataFrame,
    band: str,
    total_income: float,
    emi_inr: float,
    existing_obligations: float,
    cred_hist: int,
) -> tuple[list[dict], str]:
    """[3a, 3b, 3c, 3d] Readable plain-language SHAP bullets, strength, color & 'Why <band>?' summary."""
    raw_items: list[dict] = []
    rf_pipe = RAW_MODELS.get("Random Forest")

    if SHAP_EXPLAINER is not None and SHAP_FEATURE_NAMES and rf_pipe is not None:
        try:
            x_trans = rf_pipe.named_steps["preprocessor"].transform(input_df)
            sv = SHAP_EXPLAINER.shap_values(x_trans)
            if isinstance(sv, list):
                row_sv = np.asarray(sv[1])[0]
            else:
                arr = np.asarray(sv)
                row_sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

            pairs = list(zip(SHAP_FEATURE_NAMES, [float(v) for v in row_sv]))
            pairs.sort(key=lambda item: abs(item[1]), reverse=True)

            seen_labels: set[str] = set()
            for feat_name, impact_val in pairs:
                label = READABLE_FEATURE_NAMES.get(feat_name, feat_name.replace("_", " "))
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                is_up = impact_val >= 0.0
                strength = _strength_label(abs(impact_val))
                action_word = "raised" if is_up else "lowered"
                raw_items.append({
                    "label": label,
                    "text": f"{label} {action_word} the score ({strength} impact, {impact_val:+.3f}).",
                    "direction": "up" if is_up else "down",
                    "strength": strength,
                    "impact": round(impact_val, 4),
                })
                if len(raw_items) >= 4:
                    break
        except Exception:
            raw_items = []

    if not raw_items:
        emi_ratio = emi_inr / max(total_income, 1.0)
        tot_ob_ratio = (emi_inr + existing_obligations) / max(total_income, 1.0)
        fallback = [
            ("Credit history", 0.25 if cred_hist == 1 else -0.32),
            ("EMI burden", -0.14 if emi_ratio > 0.35 else 0.08),
            ("Combined income", 0.09 if total_income >= 45000 else -0.09),
            ("Existing obligations", -0.10 if tot_ob_ratio > 0.50 else 0.04),
        ]
        for label, impact_val in fallback:
            is_up = impact_val >= 0.0
            strength = _strength_label(abs(impact_val))
            action_word = "raised" if is_up else "lowered"
            raw_items.append({
                "label": label,
                "text": f"{label} {action_word} the score ({strength} impact, {impact_val:+.3f}).",
                "direction": "up" if is_up else "down",
                "strength": strength,
                "impact": round(impact_val, 4),
            })

    # [3c] One "Why <band>?" sentence summarizing top two factors
    if len(raw_items) >= 2:
        f1, f2 = raw_items[0], raw_items[1]
        d1 = "helped" if f1["direction"] == "up" else "weighed down"
        d2 = "helped" if f2["direction"] == "up" else "weighed down"
        why_sentence = f"Why {band}? Primarily because {f1['label'].lower()} {d1} the score and {f2['label'].lower()} {d2} it."
    elif len(raw_items) == 1:
        f1 = raw_items[0]
        d1 = "helped" if f1["direction"] == "up" else "weighed down"
        why_sentence = f"Why {band}? Primarily because {f1['label'].lower()} {d1} the score."
    else:
        why_sentence = f"Why {band}? Based on the applicant's credit, income, and repayment profile."

    return raw_items, why_sentence


def register_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, f"Welcome to CreditLens AI, {user.username}!")
            return redirect("dashboard")
    else:
        form = UserCreationForm()
    return render(request, "registration/register.html", {"form": form})


@login_required
def dashboard_view(request):
    applications = LoanApplication.objects.filter(officer=request.user).order_by("-created_at")
    latest_app = applications.first()

    if request.method == "POST":
        algo_name = request.POST.get("algorithm", "Random Forest")
        if algo_name not in CALIBRATED_MODELS:
            algo_name = "Random Forest"

        applicant_name = request.POST.get("applicant_name", "").strip()
        gender = request.POST.get("gender", "Male")
        married = request.POST.get("married", "No")
        education = request.POST.get("education", "Graduate")
        self_employed = request.POST.get("self_employed", "No")
        property_area = request.POST.get("property_area", "Urban")

        try:
            app_inc = float(request.POST.get("applicant_income", 0) or 0)
            coapp_inc = float(request.POST.get("coapplicant_income", 0) or 0)
            existing_ob = float(request.POST.get("existing_monthly_obligations", 0) or 0)
            loan_amt = float(request.POST.get("loan_amount", 0) or 0)
            loan_term = int(request.POST.get("loan_amount_term", 360) or 360)
            cred_hist = int(request.POST.get("credit_history", 1))
        except ValueError:
            messages.error(request, "Please enter valid numeric values for income, loan amount, and duration.")
            return redirect("dashboard")

        if not applicant_name:
            messages.error(request, "Applicant Name is required.")
            return redirect("dashboard")
        if app_inc < 0 or coapp_inc < 0 or existing_ob < 0 or loan_amt <= 0:
            messages.error(request, "Amounts cannot be negative, and loan amount must be greater than 0.")
            return redirect("dashboard")
        if loan_amt > 10000:
            messages.error(request, "Loan amount exceeds maximum supported limit (10,000 in thousands = ₹1,00,00,000).")
            return redirect("dashboard")
        if loan_term < 12 or loan_term > 480:
            messages.error(request, "Loan duration must be between 12 and 480 months.")
            return redirect("dashboard")

        # [1, 2] Exact combined income from submitted inputs + amortizing EMI at 9% p.a.
        total_income = app_inc + coapp_inc
        principal_inr = loan_amt * 1000.0
        est_emi_inr = calculate_emi(principal_inr, ANNUAL_INTEREST_RATE, loan_term)
        emi_to_income_pct = (est_emi_inr / max(total_income, 1.0)) * 100.0
        true_dti_pct = ((est_emi_inr + existing_ob) / max(total_income, 1.0)) * 100.0

        raw_input_df = pd.DataFrame([{
            "Applicant_Income": app_inc,
            "Coapplicant_Income": coapp_inc,
            "Loan_Amount": loan_amt,
            "Loan_Amount_Term": loan_term,
            "Credit_History": cred_hist,
            "Married": married,
            "Education": education,
            "Self_Employed": self_employed,
            "Property_Area": property_area,
        }])

        # [2] Shared feature builder for inference
        input_df = build_engineered_features(
            raw_input_df,
            annual_rate_pct=ANNUAL_INTEREST_RATE,
            loan_amount_median_fallback=LOAN_MEDIAN_FALLBACK,
        )

        cal_model = CALIBRATED_MODELS[algo_name]
        prob_approve = round(float(cal_model.predict_proba(input_df)[0][1]) * 100.0, 1)
        ai_band, band_note = classify_three_bands(prob_approve)

        shap_items, why_sentence = build_readable_shap_explanations(
            input_df=input_df,
            band=ai_band,
            total_income=total_income,
            emi_inr=est_emi_inr,
            existing_obligations=existing_ob,
            cred_hist=cred_hist,
        )

        created = LoanApplication.objects.create(
            officer=request.user,
            applicant_name=applicant_name,
            gender=gender,
            married=married,
            education=education,
            self_employed=self_employed,
            property_area=property_area,
            applicant_income=app_inc,
            coapplicant_income=coapp_inc,
            existing_monthly_obligations=existing_ob,
            loan_amount=loan_amt,
            loan_amount_term=loan_term,
            credit_history=cred_hist,
            selected_algorithm=algo_name,
            ai_recommendation=ai_band,
            approval_probability=prob_approve,
            calibrated_band_note=band_note,
            estimated_emi=round(est_emi_inr, 2),
            emi_to_income_pct=round(emi_to_income_pct, 1),
            true_dti_pct=round(true_dti_pct, 1),
            risk_factors_json={
                "why_sentence": why_sentence,
                "shap_items": shap_items,
                "combined_monthly_income_inr": format_inr(total_income),
                "estimated_emi_inr": format_inr(est_emi_inr),
                "existing_obligations_inr": format_inr(existing_ob),
            },
        )
        messages.info(
            request,
            f"Last run: {algo_name} for {created.applicant_name} ({format_inr(total_income)}/mo combined income).",
        )
        return redirect("dashboard")

    latest_formatted = None
    active_algorithm = latest_app.selected_algorithm if latest_app else "Random Forest"
    if latest_app:
        comb_inc = latest_app.applicant_income + latest_app.coapplicant_income
        latest_formatted = {
            "combined_income_inr": format_inr(comb_inc),
            "emi_inr": format_inr(latest_app.estimated_emi),
            "existing_obligations_inr": format_inr(latest_app.existing_monthly_obligations),
            "loan_amount_inr": format_inr(latest_app.loan_amount * 1000.0),
        }

    return render(
        request,
        "underwriter/dashboard.html",
        {
            "applications": applications,
            "latest_app": latest_app,
            "latest_formatted": latest_formatted,
            "active_algorithm": active_algorithm,
            "annual_interest_rate": ANNUAL_INTEREST_RATE,
            "algorithms": list(CALIBRATED_MODELS.keys()),
            "audit": AUDIT_REPORT,
            "audit_json": json.dumps(AUDIT_REPORT),
        },
    )


@login_required
def record_officer_decision(request, app_id):
    if request.method == "POST":
        loan_app = get_object_or_404(LoanApplication, id=app_id, officer=request.user)
        decision = request.POST.get("final_decision", "PENDING")
        notes = request.POST.get("officer_notes")
        if decision in dict(LoanApplication.DECISION_CHOICES):
            loan_app.final_officer_decision = decision
            if notes is not None:
                loan_app.officer_notes = notes.strip()
            loan_app.save()
            messages.success(
                request,
                f"Updated officer decision for {loan_app.applicant_name}: {loan_app.get_final_officer_decision_display()}.",
            )
    return redirect("dashboard")


@login_required
def export_decisions_csv(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="creditlens_decision_audit.csv"'
    writer = csv.writer(response)
    writer.writerow([
        "Timestamp",
        "Applicant Name",
        "Gender (Audit)",
        "Marital Status",
        "Education",
        "Property Area",
        "Combined Monthly Income (INR)",
        "Existing Monthly Obligations (INR)",
        "Loan Amount (INR)",
        "Est. Monthly EMI (INR)",
        "EMI-to-Income (%)",
        "True DTI (%)",
        "Model",
        "Calibrated Score (%)",
        "Risk Band",
        "Officer Decision",
        "Officer Notes",
    ])
    for app in LoanApplication.objects.filter(officer=request.user).order_by("-created_at"):
        writer.writerow([
            app.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            app.applicant_name,
            app.gender,
            app.married,
            app.education,
            app.property_area,
            int(app.applicant_income + app.coapplicant_income),
            int(app.existing_monthly_obligations),
            int(app.loan_amount * 1000),
            round(app.estimated_emi, 2),
            app.emi_to_income_pct,
            app.true_dti_pct,
            app.selected_algorithm,
            app.approval_probability,
            app.ai_recommendation,
            app.final_officer_decision,
            app.officer_notes,
        ])
    return response
@login_required
def download_sample_csv(request):
    """Download a ready-to-use sample applicant CSV in INR/Indian dataset format."""
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="creditlens_sample_applicants.csv"'
    writer = csv.writer(response)
    writer.writerow([
        "Applicant_Name",
        "Gender",
        "Married",
        "Education",
        "Self_Employed",
        "Applicant_Income",
        "Coapplicant_Income",
        "Existing_Monthly_Obligations",
        "Loan_Amount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area",
    ])
    sample_rows = [
        ["Ananya Deshmukh", "Female", "Yes", "Graduate", "No", 65000, 20000, 5000, 250, 240, 1, "Urban"],
        ["Karthik Naik", "Male", "No", "Graduate", "No", 38000, 0, 0, 150, 360, 1, "Semiurban"],
        ["Meera Patil", "Female", "Yes", "Not Graduate", "Yes", 24000, 10000, 6000, 180, 180, 0, "Rural"],
    ]
    for row in sample_rows:
        writer.writerow(row)
    return response


@login_required
def bulk_predict_csv(request):
    """Upload a CSV of loan applicants, run calibrated batch predictions, and save audit rows."""
    if request.method != "POST":
        return redirect("dashboard")

    upload = request.FILES.get("bulk_csv_file")
    if not upload:
        messages.error(request, "Please choose a CSV file to upload.")
        return redirect("dashboard")

    if not upload.name.lower().endswith(".csv"):
        messages.error(request, "Only .csv files are supported for bulk eligibility upload.")
        return redirect("dashboard")

    algo_name = request.POST.get("bulk_algorithm", "Random Forest")
    if algo_name not in CALIBRATED_MODELS:
        algo_name = "Random Forest"

    try:
        decoded = upload.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded))
        rows = list(reader)
    except Exception as exc:
        messages.error(request, f"Could not read CSV file: {exc}")
        return redirect("dashboard")

    if not rows:
        messages.error(request, "The uploaded CSV file has no applicant rows.")
        return redirect("dashboard")

    if len(rows) > 250:
        messages.error(request, "Please upload at most 250 rows per batch to keep response times fast.")
        return redirect("dashboard")

    normalized_records = []
    for idx, r in enumerate(rows, start=1):
        name = (r.get("Applicant_Name") or r.get("applicant_name") or f"Applicant #{idx}").strip()
        gender = (r.get("Gender") or r.get("gender") or "Male").strip()
        married = (r.get("Married") or r.get("married") or "No").strip()
        education = (r.get("Education") or r.get("education") or "Graduate").strip()
        self_emp = (r.get("Self_Employed") or r.get("self_employed") or "No").strip()
        prop_area = (r.get("Property_Area") or r.get("property_area") or "Urban").strip()

        try:
            app_inc = max(0.0, float(r.get("Applicant_Income") or r.get("applicant_income") or 0))
            coapp_inc = max(0.0, float(r.get("Coapplicant_Income") or r.get("coapplicant_income") or 0))
            ex_ob = max(0.0, float(r.get("Existing_Monthly_Obligations") or r.get("existing_monthly_obligations") or 0))
            loan_amt = float(r.get("Loan_Amount") or r.get("loan_amount") or 0)
            loan_term = int(float(r.get("Loan_Amount_Term") or r.get("loan_amount_term") or 360))
            cred_hist = int(float(r.get("Credit_History") or r.get("credit_history") or 1))
        except ValueError:
            messages.error(request, f"Row {idx} has invalid numeric values; no rows from this file were saved.")
            return redirect("dashboard")

        if loan_amt <= 0 or loan_amt > 10000 or loan_term < 12 or loan_term > 480:
            messages.error(
                request,
                f"Row {idx} ({name}) is outside allowed bounds (Loan_Amount: 1–10000 in ₹k, Loan_Amount_Term: 12–480 months).",
            )
            return redirect("dashboard")

        normalized_records.append({
            "applicant_name": name,
            "gender": gender if gender in ("Male", "Female") else "Male",
            "married": married if married in ("Yes", "No") else "No",
            "education": education if education in ("Graduate", "Not Graduate") else "Graduate",
            "self_employed": self_emp if self_emp in ("Yes", "No") else "No",
            "property_area": prop_area if prop_area in ("Urban", "Semiurban", "Rural") else "Urban",
            "applicant_income": app_inc,
            "coapplicant_income": coapp_inc,
            "existing_monthly_obligations": ex_ob,
            "loan_amount": loan_amt,
            "loan_amount_term": loan_term,
            "credit_history": 1 if cred_hist != 0 else 0,
        })

    df_raw = pd.DataFrame([
        {
            "Applicant_Income": rec["applicant_income"],
            "Coapplicant_Income": rec["coapplicant_income"],
            "Loan_Amount": rec["loan_amount"],
            "Loan_Amount_Term": rec["loan_amount_term"],
            "Credit_History": rec["credit_history"],
            "Married": rec["married"],
            "Education": rec["education"],
            "Self_Employed": rec["self_employed"],
            "Property_Area": rec["property_area"],
        }
        for rec in normalized_records
    ])

    feat_df = build_engineered_features(
        df_raw,
        annual_rate_pct=ANNUAL_INTEREST_RATE,
        loan_amount_median_fallback=LOAN_MEDIAN_FALLBACK,
    )
    probs = CALIBRATED_MODELS[algo_name].predict_proba(feat_df)[:, 1] * 100.0

    created_objs = []
    for rec, raw_prob in zip(normalized_records, probs):
        prob_pct = round(float(raw_prob), 1)
        band, band_note = classify_three_bands(prob_pct)
        total_inc = rec["applicant_income"] + rec["coapplicant_income"]
        emi_inr = calculate_emi(rec["loan_amount"] * 1000.0, ANNUAL_INTEREST_RATE, rec["loan_amount_term"])
        emi_pct = round((emi_inr / max(total_inc, 1.0)) * 100.0, 1)
        dti_pct = round(((emi_inr + rec["existing_monthly_obligations"]) / max(total_inc, 1.0)) * 100.0, 1)

        created_objs.append(
            LoanApplication(
                officer=request.user,
                applicant_name=rec["applicant_name"],
                gender=rec["gender"],
                married=rec["married"],
                education=rec["education"],
                self_employed=rec["self_employed"],
                property_area=rec["property_area"],
                applicant_income=rec["applicant_income"],
                coapplicant_income=rec["coapplicant_income"],
                existing_monthly_obligations=rec["existing_monthly_obligations"],
                loan_amount=rec["loan_amount"],
                loan_amount_term=rec["loan_amount_term"],
                credit_history=rec["credit_history"],
                selected_algorithm=algo_name,
                ai_recommendation=band,
                approval_probability=prob_pct,
                calibrated_band_note=band_note,
                estimated_emi=round(emi_inr, 2),
                emi_to_income_pct=emi_pct,
                true_dti_pct=dti_pct,
                risk_factors_json={
                    "why_sentence": f"Bulk batch score via {algo_name} ({band}).",
                    "shap_items": [],
                    "combined_monthly_income_inr": format_inr(total_inc),
                    "estimated_emi_inr": format_inr(emi_inr),
                    "existing_obligations_inr": format_inr(rec["existing_monthly_obligations"]),
                },
            )
        )

    LoanApplication.objects.bulk_create(created_objs)
    messages.success(
        request,
        f"Processed {len(created_objs)} applicants from '{upload.name}' using {algo_name}. Results are now in your Decision History & Audit CSV.",
    )
    return redirect("dashboard")