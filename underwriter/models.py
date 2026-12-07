from django.contrib.auth.models import User
from django.db import models


class LoanApplication(models.Model):
    DECISION_CHOICES = [
        ("PENDING", "Pending Officer Review"),
        ("APPROVED", "Approved by Officer"),
        ("REJECTED", "Rejected by Officer"),
    ]

    officer = models.ForeignKey(User, on_delete=models.CASCADE, related_name="loan_applications")
    applicant_name = models.CharField(max_length=120)
    gender = models.CharField(max_length=20, choices=[("Male", "Male"), ("Female", "Female")])
    married = models.CharField(max_length=10, choices=[("Yes", "Yes"), ("No", "No")])
    education = models.CharField(
        max_length=20,
        choices=[("Graduate", "Graduate"), ("Not Graduate", "Not Graduate")],
    )
    self_employed = models.CharField(max_length=10, choices=[("Yes", "Yes"), ("No", "No")])
    property_area = models.CharField(
        max_length=20,
        choices=[("Urban", "Urban"), ("Semiurban", "Semiurban"), ("Rural", "Rural")],
    )

    applicant_income = models.FloatField()
    coapplicant_income = models.FloatField(default=0.0)
    # [1] Optional existing monthly obligations in ₹ for true DTI calculation
    existing_monthly_obligations = models.FloatField(default=0.0)
    loan_amount = models.FloatField()  # Stored in thousands matching loan_data.csv
    loan_amount_term = models.IntegerField(default=360)
    credit_history = models.IntegerField(choices=[(1, "Good (1)"), (0, "Poor / None (0)")])

    selected_algorithm = models.CharField(max_length=50, default="Random Forest")
    ai_recommendation = models.CharField(max_length=30)
    approval_probability = models.FloatField()
    calibrated_band_note = models.CharField(max_length=200, blank=True)
    estimated_emi = models.FloatField(default=0.0)
    emi_to_income_pct = models.FloatField(default=0.0)
    true_dti_pct = models.FloatField(default=0.0)
    risk_factors_json = models.JSONField(default=dict)

    final_officer_decision = models.CharField(max_length=20, choices=DECISION_CHOICES, default="PENDING")
    officer_notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.applicant_name} ({self.selected_algorithm}: {self.approval_probability}%)"