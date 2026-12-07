import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# [2] Import shared feature engineering constants & function
from underwriter.ml_engine.features import (
    ANNUAL_INTEREST_RATE,
    CAT_FEATURES,
    FEATURE_COLS,
    NUM_FEATURES,
    build_engineered_features,
)

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_rate(series: pd.Series) -> float:
    if series is None or len(series) == 0:
        return 0.0
    val = float(series.mean())
    return 0.0 if np.isnan(val) else val


def _group_approval_audit(
    df_slice: pd.DataFrame,
    pred_col: str,
    col_name: str,
    ref_value: str | None = None,
) -> dict:
    groups: dict[str, float] = {}
    if col_name not in df_slice.columns:
        return {
            "groups": groups,
            "reference_group": None,
            "disparate_impact_ratio": 1.0,
            "passed_80_rule": True,
        }

    valid = df_slice.dropna(subset=[col_name])
    for val, grp in valid.groupby(col_name, observed=False):
        groups[str(val)] = round(_safe_rate(grp[pred_col]), 4)

    if not groups:
        return {
            "groups": groups,
            "reference_group": None,
            "disparate_impact_ratio": 1.0,
            "passed_80_rule": True,
        }

    ref = ref_value if ref_value in groups else max(groups, key=lambda k: groups[k])
    ref_rate = groups.get(ref, 0.0)
    non_ref_rates = {k: v for k, v in groups.items() if k != ref}
    target_rate = min(non_ref_rates.values()) if non_ref_rates else ref_rate

    if ref_rate > 0:
        di_ratio = round(float(target_rate / ref_rate), 4)
    else:
        di_ratio = 1.0 if target_rate == 0 else 0.0

    return {
        "groups": groups,
        "reference_group": ref,
        "disparate_impact_ratio": di_ratio,
        "passed_80_rule": bool(di_ratio >= 0.80),
    }


def _find_fair_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    protected_series: pd.Series,
    ref_group: str = "Male",
) -> float:
    best_thresh = 0.50
    best_score = -1.0

    ref_mask = (protected_series == ref_group).to_numpy()
    other_mask = ((protected_series != ref_group) & protected_series.notna()).to_numpy()

    if ref_mask.sum() == 0 or other_mask.sum() == 0:
        return best_thresh

    for t in np.linspace(0.30, 0.70, 41):
        preds = (probs >= t).astype(int)
        ref_rate = float(preds[ref_mask].mean())
        other_rate = float(preds[other_mask].mean())
        if ref_rate <= 0.0:
            continue

        di = other_rate / ref_rate
        acc = float((preds == y_true).mean())
        fairness_bonus = 1.0 if di >= 0.80 else di
        objective = fairness_bonus * 0.70 + acc * 0.30

        if objective > best_score:
            best_score = objective
            best_thresh = round(float(t), 3)

    return best_thresh


def _extract_feature_names(
    preprocessor: ColumnTransformer,
    num_features: list[str],
    cat_features: list[str],
) -> list[str]:
    names = list(num_features)
    if "cat" in preprocessor.named_transformers_:
        cat_pipe = preprocessor.named_transformers_["cat"]
        if hasattr(cat_pipe, "named_steps") and "onehot" in cat_pipe.named_steps:
            ohe = cat_pipe.named_steps["onehot"]
            if hasattr(ohe, "get_feature_names_out"):
                names.extend(list(ohe.get_feature_names_out(cat_features)))
                return names
    names.extend(cat_features)
    return names


def run_training_pipeline():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Loan_Status"]).copy()

    status_map = {"Y": 1, "N": 0, "1": 1, "0": 0, 1: 1, 0: 0}
    df["Target"] = df["Loan_Status"].map(status_map)
    df = df.dropna(subset=["Target"]).copy()
    df["Target"] = df["Target"].astype(int)

    # [2] Shared feature builder used during training
    engineered_df = build_engineered_features(df, annual_rate_pct=ANNUAL_INTEREST_RATE)
    loan_amt_median = float(engineered_df["Loan_Amount"].dropna().median()) if engineered_df["Loan_Amount"].notna().any() else 120.0

    protected_cols = ["Gender", "Married", "Education", "Property_Area"]
    gender_series = (
        df["Gender"].astype(str).replace({"nan": np.nan, "None": np.nan})
        if "Gender" in df.columns
        else pd.Series("Unknown", index=df.index)
    )

    X_all = engineered_df.copy()
    X_all["Gender"] = gender_series
    y = df["Target"].to_numpy()

    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X_all, y, test_size=0.20, random_state=42, stratify=y
    )

    X_train = X_train_full[FEATURE_COLS].copy()
    X_test = X_test_full[FEATURE_COLS].copy()

    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, NUM_FEATURES),
        ("cat", cat_transformer, CAT_FEATURES),
    ])

    base_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=7, min_samples_leaf=5, class_weight="balanced", random_state=42
        ),
    }

    evaluation_report: dict[str, dict] = {}
    trained_pipelines: dict[str, Pipeline] = {}
    calibrated_pipelines: dict[str, CalibratedClassifierCV] = {}
    roc_curves: dict[str, dict] = {}

    n_splits = min(5, int(np.bincount(y).min()))
    use_cv = n_splits >= 2
    cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42) if use_cv else None

    for name, clf in base_models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)

        cal_cv = min(3, int(np.bincount(y_train).min()))
        if cal_cv >= 2:
            cal_pipe = CalibratedClassifierCV(estimator=pipe, method="sigmoid", cv=cal_cv)
            cal_pipe.fit(X_train, y_train)
            y_probs = cal_pipe.predict_proba(X_test)[:, 1]
        else:
            cal_pipe = pipe
            y_probs = pipe.predict_proba(X_test)[:, 1]

        y_pred = pipe.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        if len(np.unique(y_test)) > 1:
            auc_score = round(float(roc_auc_score(y_test, y_probs)), 4)
            fpr, tpr, _ = roc_curve(y_test, y_probs)
            step = max(1, len(fpr) // 25)
            roc_pts_fpr = [round(float(x), 3) for x in fpr[::step]]
            roc_pts_tpr = [round(float(x), 3) for x in tpr[::step]]
        else:
            auc_score = 0.5
            roc_pts_fpr = [0.0, 1.0]
            roc_pts_tpr = [0.0, 1.0]

        roc_curves[name] = {
            "auc": auc_score,
            "fpr": roc_pts_fpr,
            "tpr": roc_pts_tpr,
        }

        if use_cv and cv_splitter is not None:
            cv_f1 = cross_val_score(pipe, engineered_df[FEATURE_COLS], y, cv=cv_splitter, scoring="f1")
            cv_acc = cross_val_score(pipe, engineered_df[FEATURE_COLS], y, cv=cv_splitter, scoring="accuracy")
            cv_f1_mean, cv_f1_std = round(float(cv_f1.mean()), 4), round(float(cv_f1.std()), 4)
            cv_acc_mean, cv_acc_std = round(float(cv_acc.mean()), 4), round(float(cv_acc.std()), 4)
        else:
            cv_f1_mean = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
            cv_f1_std = 0.0
            cv_acc_mean = round(float((y_pred == y_test).mean()), 4)
            cv_acc_std = 0.0

        evaluation_report[name] = {
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": auc_score,
            "cv_f1_mean": cv_f1_mean,
            "cv_f1_std": cv_f1_std,
            "cv_acc_mean": cv_acc_mean,
            "cv_acc_std": cv_acc_std,
            "confusion_matrix": {
                "true_rejections_TN": int(tn),
                "false_approvals_FP": int(fp),
                "false_rejections_FN": int(fn),
                "true_approvals_TP": int(tp),
            },
        }
        trained_pipelines[name] = pipe
        calibrated_pipelines[name] = cal_pipe

    rf_pipe = trained_pipelines["Random Forest"]
    all_feature_names = _extract_feature_names(rf_pipe.named_steps["preprocessor"], NUM_FEATURES, CAT_FEATURES)
    importances = rf_pipe.named_steps["classifier"].feature_importances_
    n_imp = min(len(all_feature_names), len(importances))
    feature_importance_dict = dict(
        sorted(
            zip(all_feature_names[:n_imp], [round(float(i), 4) for i in importances[:n_imp]]),
            key=lambda x: x[1],
            reverse=True,
        )
    )

    audit_df = X_test_full[protected_cols].copy()
    rf_probs_test = calibrated_pipelines["Random Forest"].predict_proba(X_test)[:, 1]
    audit_df["RF_Pred_Before"] = rf_pipe.predict(X_test)

    mitigated_threshold = _find_fair_threshold(y_test, rf_probs_test, audit_df["Gender"], ref_group="Male")
    audit_df["RF_Pred_Mitigated"] = (rf_probs_test >= mitigated_threshold).astype(int)

    gender_before = _group_approval_audit(audit_df, "RF_Pred_Before", "Gender", ref_value="Male")
    gender_after = _group_approval_audit(audit_df, "RF_Pred_Mitigated", "Gender", ref_value="Male")

    extended_audits = {
        "Married": _group_approval_audit(audit_df, "RF_Pred_Mitigated", "Married"),
        "Education": _group_approval_audit(audit_df, "RF_Pred_Mitigated", "Education"),
        "Property_Area": _group_approval_audit(audit_df, "RF_Pred_Mitigated", "Property_Area"),
    }

    shap_explainer = None
    if HAS_SHAP:
        try:
            sample_n = min(100, len(X_train))
            if sample_n > 0:
                x_bg_trans = rf_pipe.named_steps["preprocessor"].transform(
                    X_train.sample(sample_n, random_state=42)
                )
                shap_explainer = shap.TreeExplainer(rf_pipe.named_steps["classifier"], x_bg_trans)
        except Exception:
            shap_explainer = None

    audit_summary = {
        "models": evaluation_report,
        "roc_curves": roc_curves,
        "feature_importance": feature_importance_dict,
        "fairness_audit": {
            "gender_before": gender_before,
            "gender_after": gender_after,
            "mitigation_threshold": mitigated_threshold,
            "mitigation_method": "Class-balanced training + post-hoc probability threshold adjustment",
            "extended_attributes": extended_audits,
        },
        "calibration_note": (
            "Probabilities are calibrated via sigmoid/Platt scaling (CalibratedClassifierCV) so scores reflect "
            "empirical repayment likelihood rather than raw tree vote shares."
        ),
        "shap_enabled": bool(shap_explainer is not None),
        "annual_interest_rate": ANNUAL_INTEREST_RATE,
        "loan_amount_median_fallback": loan_amt_median,
    }

    bundle = {
        "raw_models": trained_pipelines,
        "calibrated_models": calibrated_pipelines,
        "shap_explainer": shap_explainer,
        "shap_feature_names": all_feature_names,
        "feature_cols": FEATURE_COLS,
        "mitigation_threshold": mitigated_threshold,
        "loan_amount_median_fallback": loan_amt_median,
    }

    joblib.dump(bundle, ARTIFACT_DIR / "loan_models.joblib")
    with open(ARTIFACT_DIR / "model_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("Training, Calibration, Fairness Audit & SHAP Bundle Complete!")


if __name__ == "__main__":
    run_training_pipeline()