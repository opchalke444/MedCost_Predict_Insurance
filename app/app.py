"""MedCostPredict — Indian Individual Health Insurance Premium Estimator.

Applied ML demonstration built with Streamlit and scikit-learn:
  1. Premium Prediction with Split Conformal Intervals & Live SHAP Breakdown
  2. 7-Model Cross-Validation & GridSearchCV Hyperparameter Tuning Performance
  3. Global & Local SHAP Explainability
  4. Dataset EDA, Multicollinearity (VIF) & Feature Ablation Analysis
  5. Prediction Reliability, Conformal Coverage & Subgroup Error Analysis

No login, database, or user-input storage. Educational synthetic-data demo only.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths and Training Schema Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_health_insurance_model.joblib"
SHAP_ARTIFACTS_PATH = PROJECT_ROOT / "models" / "shap_explainer_artifacts.joblib"
CONFORMAL_META_PATH = PROJECT_ROOT / "models" / "conformal_metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "medcost_logo.png"

APP_NAME = "MedCostPredict"
APP_SUBTITLE = "Indian Individual Health Insurance Premium Estimator"

FEATURE_COLUMNS = [
    "age",
    "gender",
    "height_cm",
    "weight_kg",
    "bmi",
    "diabetes",
    "blood_pressure",
    "heart_disease",
    "asthma",
    "smoking",
    "alcohol_consumption",
    "previous_surgeries",
    "sum_insured",
    "policy_term",
]

GENDER_OPTIONS = ["Male", "Female", "Other"]
YES_NO_OPTIONS = ["No", "Yes"]
SUM_INSURED_OPTIONS = [300000, 500000, 1000000, 1500000, 2000000]
POLICY_TERM_OPTIONS = [2, 3, 5, 10]

# Bounds observed in the 5,000-row synthetic training dataset (warnings only,
# NOT real-world insurer eligibility rules).
DATASET_RANGES = {
    "age": (18, 75),
    "height_cm": (140.0, 195.0),
    "weight_kg": (35.0, 119.4),
    "previous_surgeries": (0, 3),
}


# ---------------------------------------------------------------------------
# Pure Helpers (Formatting, BMI, Validation, Inference, SHAP, Conformal)
# ---------------------------------------------------------------------------
def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a numeric amount in Indian Rupee (lakhs/crores) grouping."""
    negative = amount < 0
    amount = abs(float(amount))
    formatted = f"{amount:.{decimals}f}"
    if "." in formatted:
        int_part, dec_part = formatted.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part, dec_suffix = formatted, ""

    if len(int_part) > 3:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        int_part = ",".join(reversed(groups)) + "," + last_three

    prefix = "-₹" if negative else "₹"
    return f"{prefix}{int_part}{dec_suffix}"


def format_sum_insured_short(value: int) -> str:
    """Format sum insured cleanly in Lakhs for compact controls."""
    return f"₹{value // 100000}L"


def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    """Calculate BMI from height in cm and weight in kg."""
    if height_cm <= 0:
        raise ValueError("Height must be greater than 0 cm to calculate BMI.")
    if weight_kg <= 0:
        raise ValueError("Weight must be greater than 0 kg to calculate BMI.")
    height_m = float(height_cm) / 100.0
    return float(weight_kg) / (height_m ** 2)


def bmi_category(bmi: float) -> tuple[str, str]:
    """Return standard WHO BMI reference category label and accent color."""
    if bmi < 18.5:
        return "Underweight", "#0284C7"
    if bmi < 25.0:
        return "Normal", "#059669"
    if bmi < 30.0:
        return "Overweight", "#D97706"
    return "Obese", "#DC2626"


def validate_inputs(
    age: int | float,
    gender: str | None,
    height_cm: float,
    weight_kg: float,
    diabetes: str | None,
    blood_pressure: str | None,
    heart_disease: str | None,
    asthma: str | None,
    smoking: str | None,
    alcohol_consumption: str | None,
    previous_surgeries: int | float,
    sum_insured: int | float | None,
    policy_term: int | float | None,
) -> tuple[list[str], list[str]]:
    """Validate user inputs against physical constraints and training schema."""
    errors: list[str] = []
    warnings: list[str] = []

    if age is None or not float(age).is_integer() or age <= 0 or age > 120:
        errors.append("Age must be a whole number between 1 and 120 years.")
    elif not (DATASET_RANGES["age"][0] <= age <= DATASET_RANGES["age"][1]):
        warnings.append(
            f"Age ({int(age)}) is outside the 18–75 year range represented in "
            "the synthetic demonstration dataset."
        )

    if height_cm is None or height_cm <= 0:
        errors.append("Height must be greater than 0 cm.")
    elif height_cm < 50 or height_cm > 250:
        errors.append("Height must be between 50 cm and 250 cm.")
    elif not (DATASET_RANGES["height_cm"][0] <= height_cm <= DATASET_RANGES["height_cm"][1]):
        warnings.append(
            f"Height ({height_cm:.1f} cm) is outside the 140.0–195.0 cm range "
            "represented in the synthetic demonstration dataset."
        )

    if weight_kg is None or weight_kg <= 0:
        errors.append("Weight must be greater than 0 kg.")
    elif weight_kg < 10 or weight_kg > 300:
        errors.append("Weight must be between 10 kg and 300 kg.")
    elif not (DATASET_RANGES["weight_kg"][0] <= weight_kg <= DATASET_RANGES["weight_kg"][1]):
        warnings.append(
            f"Weight ({weight_kg:.1f} kg) is outside the 35.0–119.4 kg range "
            "represented in the synthetic demonstration dataset."
        )

    if (
        previous_surgeries is None
        or not float(previous_surgeries).is_integer()
        or previous_surgeries < 0
    ):
        errors.append("Previous surgeries must be a non-negative whole number (0 or more).")
    elif previous_surgeries > DATASET_RANGES["previous_surgeries"][1]:
        warnings.append(
            f"Previous surgeries ({int(previous_surgeries)}) exceeds the 0–3 range "
            "represented in the synthetic demonstration dataset."
        )

    if sum_insured is None or sum_insured <= 0:
        errors.append("Please select a valid Sum Insured amount in INR.")
    elif int(sum_insured) not in SUM_INSURED_OPTIONS:
        warnings.append(
            "Sum insured is outside the standard options represented in the "
            "synthetic dataset (₹3L, ₹5L, ₹10L, ₹15L, ₹20L)."
        )

    if policy_term not in POLICY_TERM_OPTIONS:
        errors.append("Please select a Policy Term of 2, 3, 5, or 10 years.")

    categorical_checks = {
        "Gender": (gender, GENDER_OPTIONS),
        "Diabetes": (diabetes, YES_NO_OPTIONS),
        "Blood pressure": (blood_pressure, YES_NO_OPTIONS),
        "Heart disease": (heart_disease, YES_NO_OPTIONS),
        "Asthma": (asthma, YES_NO_OPTIONS),
        "Smoking": (smoking, YES_NO_OPTIONS),
        "Alcohol consumption": (alcohol_consumption, YES_NO_OPTIONS),
    }
    for label, (val, allowed) in categorical_checks.items():
        if val not in allowed:
            errors.append(f"{label} must be selected ({', '.join(allowed)}).")

    return errors, warnings


def build_input_dataframe(
    age: int,
    gender: str,
    height_cm: float,
    weight_kg: float,
    diabetes: str,
    blood_pressure: str,
    heart_disease: str,
    asthma: str,
    smoking: str,
    alcohol_consumption: str,
    previous_surgeries: int,
    sum_insured: int,
    policy_term: int,
) -> tuple[pd.DataFrame, float]:
    """Calculate BMI automatically and return a one-row DataFrame in training column order."""
    bmi = calculate_bmi(height_cm, weight_kg)
    row = pd.DataFrame(
        [
            {
                "age": int(age),
                "gender": gender,
                "height_cm": float(height_cm),
                "weight_kg": float(weight_kg),
                "bmi": float(bmi),
                "diabetes": diabetes,
                "blood_pressure": blood_pressure,
                "heart_disease": heart_disease,
                "asthma": asthma,
                "smoking": smoking,
                "alcohol_consumption": alcohol_consumption,
                "previous_surgeries": int(previous_surgeries),
                "sum_insured": int(sum_insured),
                "policy_term": int(policy_term),
            }
        ]
    )
    return row[FEATURE_COLUMNS], float(bmi)


def predict_premium(pipeline: Any, input_df: pd.DataFrame) -> float:
    """Run inference using the fitted scikit-learn pipeline."""
    prediction = float(pipeline.predict(input_df)[0])
    return max(0.0, prediction)


def predict_across_terms(pipeline: Any, base_row: pd.DataFrame) -> dict[int, float]:
    """Predict annual premium across all supported policy terms for comparison."""
    results: dict[int, float] = {}
    for term in POLICY_TERM_OPTIONS:
        row_copy = base_row.copy()
        row_copy["policy_term"] = term
        results[term] = predict_premium(pipeline, row_copy)
    return results


def predict_across_coverage(pipeline: Any, base_row: pd.DataFrame) -> dict[int, float]:
    """Predict annual premium across all supported sum-insured tiers."""
    results: dict[int, float] = {}
    for cover in SUM_INSURED_OPTIONS:
        row_copy = base_row.copy()
        row_copy["sum_insured"] = cover
        results[cover] = predict_premium(pipeline, row_copy)
    return results


def compute_conformal_interval(
    prediction: float, half_width_q: float
) -> tuple[float, float]:
    """Return non-negative split conformal interval [y_hat - q, y_hat + q]."""
    low = max(0.0, float(prediction) - float(half_width_q))
    high = float(prediction) + float(half_width_q)
    return low, high


def compute_shap_contributions(
    pipeline: Any, shap_artifacts: dict[str, Any] | None, input_df: pd.DataFrame
) -> tuple[float, list[tuple[str, Any, float]]] | None:
    """Compute exact per-feature additive SHAP contributions for a single input row."""
    if not shap_artifacts or shap_artifacts.get("coef") is None:
        return None
    preprocessor = pipeline.named_steps["preprocessor"]
    xt = preprocessor.transform(input_df)[0]
    phi_t = np.asarray(shap_artifacts["coef"], dtype=float) * (
        xt - np.asarray(shap_artifacts["bg_mean_t"], dtype=float)
    )
    expected_val = float(shap_artifacts["expected_value"])
    contribs: list[tuple[str, Any, float]] = []
    for col in shap_artifacts["orig_cols"]:
        idxs = shap_artifacts["group_indices"][col]
        phi_col = float(np.sum(phi_t[idxs]))
        raw_val = input_df[col].iloc[0]
        contribs.append((col, raw_val, phi_col))
    contribs.sort(key=lambda item: abs(item[2]), reverse=True)
    return expected_val, contribs


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML pipeline...")
def load_model(model_path: str) -> Any:
    """Load and cache the fitted scikit-learn pipeline from disk."""
    return joblib.load(model_path)


@st.cache_resource
def load_shap_artifacts(path_str: str) -> dict[str, Any] | None:
    """Load cached SHAP explainer background metadata if present."""
    p = Path(path_str)
    if not p.exists():
        return None
    return joblib.load(p)


@st.cache_data
def load_conformal_metadata(path_str: str) -> dict[str, Any] | None:
    """Load split conformal calibration quantiles and coverage stats."""
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_report_csv(filename: str) -> pd.DataFrame | None:
    """Load a report CSV from reports/ if available."""
    p = REPORTS_DIR / filename
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data
def load_json_report(filename: str) -> dict[str, Any] | None:
    """Load a JSON summary from reports/ if available."""
    p = REPORTS_DIR / filename
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_logo_data_uri(logo_path: str) -> str | None:
    """Read local PNG logo and encode as a base64 data URI for inline HTML rendering."""
    path = Path(logo_path)
    if not path.exists():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------------------------
# State Helpers
# ---------------------------------------------------------------------------
def init_default_state() -> None:
    """Initialize form widget defaults once per session."""
    defaults: dict[str, Any] = {
        "inp_age": 0,
        "ctrl_gender": "Male",
        "inp_height": 0.0,
        "inp_weight": 0.0,
        "ctrl_diabetes": "No",
        "ctrl_bp": "No",
        "ctrl_heart": "No",
        "ctrl_asthma": "No",
        "ctrl_smoking": "No",
        "ctrl_alcohol": "No",
        "inp_surgeries": 0,
        "ctrl_sum_insured": 500000,
        "ctrl_policy_term": 3,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# UI Styling & Visual Components
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean SaaS-grade styling for cards, rounded hero, and responsiveness."""
    st.markdown(
        """
        <style>
        /* Keep Streamlit header transparent (for Deploy button) and pad container below it */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        footer {visibility: hidden;}
        div[data-testid="InputInstructions"] {
            display: none !important;
        }

        /* Layout & page rhythm */
        .block-container {
            padding-top: 3.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1220px;
        }

        /* Hero banner — full 4-corner rounded card */
        .mc-hero {
            background: radial-gradient(circle at 88% 18%, rgba(45, 212, 191, 0.28), transparent 45%),
                        linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0D9488 100%);
            border-radius: 18px;
            overflow: hidden;
            padding: 1.55rem 1.85rem;
            color: #FFFFFF;
            margin-top: 0.2rem;
            margin-bottom: 1.05rem;
            box-shadow: 0 12px 30px -12px rgba(15, 23, 42, 0.42);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.2rem;
        }
        .mc-hero-left {
            max-width: 820px;
        }
        .mc-hero-brand {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .mc-hero-icon {
            width: 60px;
            height: 60px;
            border-radius: 15px;
            background: rgba(255, 255, 255, 0.95);
            border: 1px solid rgba(255, 255, 255, 0.45);
            padding: 5px;
            box-shadow: 0 6px 16px -4px rgba(15, 23, 42, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            overflow: hidden;
        }
        .mc-hero-icon img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
        }
        .mc-hero-title {
            font-size: 2.0rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            line-height: 1.12;
            margin: 0;
            color: #FFFFFF;
        }
        .mc-hero-sub {
            font-size: 0.96rem;
            color: #E2E8F0;
            margin: 0.5rem 0 0 0;
            line-height: 1.48;
        }

        /* Elevated cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 16px !important;
            padding: 0.3rem 0.3rem 0.75rem 0.3rem !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #CBD5E1 !important;
        }
        .mc-card-title {
            font-size: 0.98rem;
            font-weight: 750;
            color: #0F172A;
            margin-bottom: 0.18rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .mc-step-dot {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background: #0D9488;
            color: #FFFFFF;
            font-size: 0.74rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .mc-card-sub {
            font-size: 0.81rem;
            color: #64748B;
            margin-bottom: 0.78rem;
        }

        /* Result hero card */
        .mc-result-hero {
            background: linear-gradient(145deg, #F0FDFA 0%, #FFFFFF 70%);
            border: 1.5px solid #99F6E4;
            border-radius: 16px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 14px -4px rgba(13, 148, 136, 0.14);
        }
        .mc-result-eyebrow {
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #0F766E;
        }
        .mc-result-price {
            font-size: 2.35rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin: 0.25rem 0 0.25rem 0;
        }
        .mc-result-unit {
            font-size: 0.96rem;
            font-weight: 500;
            color: #475569;
        }
        .mc-interval-pill {
            display: inline-block;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #065F46;
            border-radius: 10px;
            padding: 0.36rem 0.72rem;
            font-size: 0.82rem;
            font-weight: 650;
            margin-top: 0.35rem;
            margin-bottom: 0.25rem;
        }
        .mc-result-meta {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.35rem;
            line-height: 1.5;
        }

        /* Non-truncating KPI grid for research tabs */
        .mc-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.75rem;
            margin-bottom: 1rem;
        }
        .mc-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        }
        .mc-kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .mc-kpi-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F172A;
            margin-top: 0.22rem;
        }
        .mc-kpi-sub {
            font-size: 0.77rem;
            color: #0F766E;
            margin-top: 0.15rem;
            font-weight: 600;
        }

        /* Pre-submit guide steps */
        .mc-guide-list {
            display: flex;
            flex-direction: column;
            gap: 0.65rem;
            margin: 0.8rem 0 0.9rem 0;
        }
        .mc-guide-item {
            display: flex;
            align-items: flex-start;
            gap: 0.65rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.72rem 0.85rem;
        }
        .mc-guide-num {
            width: 24px;
            height: 24px;
            border-radius: 8px;
            background: #CCFBF1;
            color: #0F766E;
            font-size: 0.78rem;
            font-weight: 750;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .mc-guide-text {
            font-size: 0.84rem;
            color: #334155;
            line-height: 1.4;
        }
        .mc-guide-text b {
            color: #0F172A;
        }

        /* BMI gauge bar */
        .mc-bmi-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-top: 0.45rem;
        }
        .mc-bmi-top {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 0.45rem;
        }
        .mc-bmi-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
        }
        .mc-bmi-num {
            font-size: 1.08rem;
            font-weight: 750;
            color: #0F172A;
        }
        .mc-bmi-pill {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            margin-left: 0.4rem;
        }
        .mc-bmi-track {
            position: relative;
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(
                90deg,
                #38BDF8 0%, #38BDF8 24%,
                #10B981 24%, #10B981 52%,
                #F59E0B 52%, #F59E0B 72%,
                #EF4444 72%, #EF4444 100%
            );
            margin: 0.35rem 0 0.25rem 0;
        }
        .mc-bmi-marker {
            position: absolute;
            top: -4px;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: #0F172A;
            border: 2.5px solid #FFFFFF;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
            transform: translateX(-50%);
        }
        .mc-bmi-scale {
            display: flex;
            justify-content: space-between;
            font-size: 0.68rem;
            color: #64748B;
        }

        /* Factor chips */
        .mc-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.25rem;
            margin-bottom: 0.65rem;
        }
        .mc-chip {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.24rem 0.62rem;
            border-radius: 999px;
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
        }
        .mc-chip-warn {
            background: #FEF3C7;
            color: #92400E;
            border-color: #FDE68A;
        }
        .mc-chip-ok {
            background: #ECFDF5;
            color: #065F46;
            border-color: #A7F3D0;
        }

        /* Comparison & SHAP bar rows */
        .mc-bar-list {
            display: flex;
            flex-direction: column;
            gap: 0.55rem;
            margin-top: 0.4rem;
            margin-bottom: 0.5rem;
        }
        .mc-bar-row {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
        }
        .mc-bar-row.active {
            background: #F0FDFA;
            border-color: #0D9488;
        }
        .mc-bar-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.82rem;
            margin-bottom: 0.32rem;
        }
        .mc-bar-label {
            font-weight: 650;
            color: #334155;
        }
        .mc-bar-row.active .mc-bar-label {
            color: #0F766E;
        }
        .mc-bar-val {
            font-weight: 750;
            color: #0F172A;
        }
        .mc-bar-bg {
            height: 7px;
            border-radius: 999px;
            background: #E2E8F0;
            overflow: hidden;
        }
        .mc-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: #94A3B8;
        }
        .mc-bar-row.active .mc-bar-fill {
            background: linear-gradient(90deg, #0D9488, #14B8A6);
        }
        .mc-shap-pos {
            background: linear-gradient(90deg, #E11D48, #FB7185) !important;
        }
        .mc-shap-neg {
            background: linear-gradient(90deg, #0D9488, #2DD4BF) !important;
        }

        /* Primary CTA button */
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 12px !important;
            padding: 0.75rem 1.2rem !important;
            font-weight: 700 !important;
            font-size: 1.02rem !important;
            box-shadow: 0 6px 18px -6px rgba(13, 148, 136, 0.55);
        }

        @media (max-width: 768px) {
            .mc-hero {
                padding: 1.25rem 1.15rem;
            }
            .mc-hero-title {
                font-size: 1.55rem;
            }
            .mc-result-price {
                font-size: 1.9rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_bmi_gauge_html(bmi: float | None, label_text: str) -> str:
    """Build an inline HTML/CSS BMI visual range bar (non-editable)."""
    if bmi is None:
        return f"""
        <div class="mc-bmi-card">
            <div class="mc-bmi-top">
                <span class="mc-bmi-title">{label_text}</span>
                <span class="mc-bmi-title">Enter height &amp; weight to calculate</span>
            </div>
            <div class="mc-bmi-track"></div>
            <div class="mc-bmi-scale">
                <span>Underweight (&lt;18.5)</span>
                <span>Normal (18.5–24.9)</span>
                <span>Overweight (25–29.9)</span>
                <span>Obese (30+)</span>
            </div>
        </div>
        """
    cat, color = bmi_category(bmi)
    pct = max(2.0, min(98.0, ((bmi - 12.0) / 30.0) * 100.0))
    return f"""
    <div class="mc-bmi-card">
        <div class="mc-bmi-top">
            <span class="mc-bmi-title">{label_text}</span>
            <span>
                <span class="mc-bmi-num">{bmi:.2f} kg/m²</span>
                <span class="mc-bmi-pill" style="background:{color}1A;color:{color};border:1px solid {color}40;">{cat}</span>
            </span>
        </div>
        <div class="mc-bmi-track">
            <div class="mc-bmi-marker" style="left:{pct:.1f}%;"></div>
        </div>
        <div class="mc-bmi-scale">
            <span>Underweight (&lt;18.5)</span>
            <span>Normal (18.5–24.9)</span>
            <span>Overweight (25–29.9)</span>
            <span>Obese (30+)</span>
        </div>
    </div>
    """


def render_comparison_bars_html(items: list[tuple[str, float, bool]]) -> str:
    """Render clean horizontal bar comparison rows for terms or coverage tiers."""
    max_val = max((val for _, val, _ in items), default=1.0) or 1.0
    rows_html = '<div class="mc-bar-list">'
    for label, val, is_active in items:
        width_pct = max(8.0, min(100.0, (val / max_val) * 100.0))
        active_cls = " active" if is_active else ""
        badge = " · Selected" if is_active else ""
        rows_html += (
            f'<div class="mc-bar-row{active_cls}">'
            f'<div class="mc-bar-head">'
            f'<span class="mc-bar-label">{label}{badge}</span>'
            f'<span class="mc-bar-val">{format_inr(val, decimals=2)}/yr</span>'
            f"</div>"
            f'<div class="mc-bar-bg"><div class="mc-bar-fill" style="width:{width_pct:.1f}%;"></div></div>'
            f"</div>"
        )
    rows_html += "</div>"
    return rows_html


def render_shap_bars_html(
    expected_val: float, contribs: list[tuple[str, Any, float]], final_pred: float
) -> str:
    """Render additive per-customer SHAP contribution bars."""
    top = contribs[:8]
    max_abs = max((abs(c[2]) for c in top), default=1.0) or 1.0
    html = (
        f'<div class="mc-card-sub" style="margin-bottom:0.55rem;">'
        f"Baseline <b>E[f(X)] = {format_inr(expected_val, 2)}</b> → "
        f"Model Output <b>f(x) = {format_inr(final_pred, 2)}</b> "
        f"(top {len(top)} feature contributions φᵢ shown)</div>"
        '<div class="mc-bar-list">'
    )
    for col, raw_val, phi in top:
        val_disp = f"{raw_val:.2f}" if isinstance(raw_val, (float, np.floating)) else str(raw_val)
        pct = max(5.0, min(100.0, (abs(phi) / max_abs) * 100.0))
        sign = "+" if phi >= 0 else "-"
        cls = "mc-shap-pos" if phi >= 0 else "mc-shap-neg"
        color = "#BE123C" if phi >= 0 else "#0F766E"
        html += (
            '<div class="mc-bar-row">'
            '<div class="mc-bar-head">'
            f'<span class="mc-bar-label">{col} = <code>{val_disp}</code></span>'
            f'<span class="mc-bar-val" style="color:{color};">{sign}{format_inr(abs(phi), 2)}</span>'
            "</div>"
            f'<div class="mc-bar-bg"><div class="mc-bar-fill {cls}" style="width:{pct:.1f}%;"></div></div>'
            "</div>"
        )
    html += "</div>"
    return html


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def render_prediction_tab(
    pipeline: Any,
    shap_artifacts: dict[str, Any] | None,
    conformal_meta: dict[str, Any] | None,
) -> None:
    """Tab 1: Premium Prediction with conformal interval & live SHAP breakdown."""
    input_col, output_col = st.columns([1.2, 1.0], gap="large")

    with input_col:
        with st.form(
            "medcost_estimator_form",
            clear_on_submit=False,
            enter_to_submit=False,
            border=False,
        ):
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title"><span class="mc-step-dot">1</span>Personal &amp; Body Metrics</div>'
                    '<div class="mc-card-sub">BMI is calculated automatically from height and weight—no manual entry needed.</div>',
                    unsafe_allow_html=True,
                )
                p_c1, p_c2 = st.columns([1, 1.35])
                with p_c1:
                    age = st.number_input(
                        "Age (years)",
                        min_value=0,
                        max_value=120,
                        step=1,
                        key="inp_age",
                        help="Synthetic dataset range: 18 to 75 years.",
                    )
                with p_c2:
                    gender = st.segmented_control(
                        "Gender",
                        options=GENDER_OPTIONS,
                        selection_mode="single",
                        key="ctrl_gender",
                    )

                p_c3, p_c4 = st.columns(2)
                with p_c3:
                    height_cm = st.number_input(
                        "Height (cm)",
                        min_value=0.0,
                        max_value=250.0,
                        step=0.5,
                        format="%.1f",
                        key="inp_height",
                        help="Synthetic dataset range: 140.0 to 195.0 cm.",
                    )
                with p_c4:
                    weight_kg = st.number_input(
                        "Weight (kg)",
                        min_value=0.0,
                        max_value=300.0,
                        step=0.5,
                        format="%.1f",
                        key="inp_weight",
                        help="Synthetic dataset range: 35.0 to 119.4 kg.",
                    )

                preview_bmi = (
                    calculate_bmi(height_cm, weight_kg)
                    if (height_cm > 0 and weight_kg > 0)
                    else None
                )
                st.markdown(
                    render_bmi_gauge_html(preview_bmi, "Auto-Calculated BMI (read-only)"),
                    unsafe_allow_html=True,
                )

            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title"><span class="mc-step-dot">2</span>Health Indicators &amp; Lifestyle</div>'
                    '<div class="mc-card-sub">Select conditions and habits matching your profile.</div>',
                    unsafe_allow_html=True,
                )
                h_c1, h_c2, h_c3 = st.columns(3)
                with h_c1:
                    diabetes = st.segmented_control("Diabetes", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_diabetes")
                    asthma = st.segmented_control("Asthma", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_asthma")
                with h_c2:
                    blood_pressure = st.segmented_control("Blood Pressure", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_bp")
                    smoking = st.segmented_control("Smoking", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_smoking")
                with h_c3:
                    heart_disease = st.segmented_control("Heart Disease", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_heart")
                    alcohol_consumption = st.segmented_control("Alcohol Consumption", options=YES_NO_OPTIONS, selection_mode="single", key="ctrl_alcohol")

                previous_surgeries = st.number_input(
                    "Previous Surgeries",
                    min_value=0,
                    max_value=20,
                    step=1,
                    key="inp_surgeries",
                    help="Non-negative whole number. Synthetic dataset range: 0 to 3.",
                )

            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title"><span class="mc-step-dot">3</span>Policy &amp; Coverage</div>'
                    '<div class="mc-card-sub">Sum insured is the coverage cap, not the annual premium.</div>',
                    unsafe_allow_html=True,
                )
                sum_insured = st.segmented_control(
                    "Sum Insured (Coverage in INR)",
                    options=SUM_INSURED_OPTIONS,
                    format_func=format_sum_insured_short,
                    selection_mode="single",
                    key="ctrl_sum_insured",
                )
                policy_term = st.segmented_control(
                    "Policy Term",
                    options=POLICY_TERM_OPTIONS,
                    format_func=lambda y: f"{y} Years",
                    selection_mode="single",
                    key="ctrl_policy_term",
                )

            submitted = st.form_submit_button(
                "Estimate Annual Premium",
                type="primary",
                width="stretch",
            )

    with output_col:
        if not submitted:
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title">Ready to Estimate</div>'
                    '<div class="mc-card-sub">Enter your personal, health, and coverage details on the left, then press <b>Estimate Annual Premium</b>.</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    """
                    <div class="mc-result-hero">
                        <div class="mc-result-eyebrow">Live Model Output Preview</div>
                        <div class="mc-result-price">₹ — — <span class="mc-result-unit">/ year</span></div>
                        <div class="mc-result-meta">
                            Your personalized annual premium estimate, 90% conformal uncertainty interval,
                            and per-feature SHAP explanation will appear here.
                        </div>
                    </div>
                    <div class="mc-guide-list">
                        <div class="mc-guide-item">
                            <div class="mc-guide-num">1</div>
                            <div class="mc-guide-text"><b>Automatic BMI:</b> Computed directly from height and weight with a WHO reference gauge.</div>
                        </div>
                        <div class="mc-guide-item">
                            <div class="mc-guide-num">2</div>
                            <div class="mc-guide-text"><b>SHAP &amp; Conformal Interval:</b> Explains which features pushed the estimate up or down plus calibrated uncertainty bounds.</div>
                        </div>
                        <div class="mc-guide-item">
                            <div class="mc-guide-num">3</div>
                            <div class="mc-guide-text"><b>Zero Storage:</b> No login required and health inputs are never saved or logged.</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(
                    "**Synthetic Data Notice:** This application demonstrates a scikit-learn "
                    "pipeline trained on 5,000 synthetic Indian health-insurance records. "
                    "It is an educational model estimate, not an insurer quotation."
                )
        else:
            errors, warnings = validate_inputs(
                age=age,
                gender=gender,
                height_cm=height_cm,
                weight_kg=weight_kg,
                diabetes=diabetes,
                blood_pressure=blood_pressure,
                heart_disease=heart_disease,
                asthma=asthma,
                smoking=smoking,
                alcohol_consumption=alcohol_consumption,
                previous_surgeries=previous_surgeries,
                sum_insured=sum_insured,
                policy_term=policy_term,
            )

            if errors:
                with st.container(border=True):
                    st.markdown('<div class="mc-card-title">Please Check Your Inputs</div>', unsafe_allow_html=True)
                    for err in errors:
                        st.error(err)
            else:
                for warn in warnings:
                    st.warning(warn)

                input_df, calculated_bmi = build_input_dataframe(
                    age=int(age),
                    gender=str(gender),
                    height_cm=float(height_cm),
                    weight_kg=float(weight_kg),
                    diabetes=str(diabetes),
                    blood_pressure=str(blood_pressure),
                    heart_disease=str(heart_disease),
                    asthma=str(asthma),
                    smoking=str(smoking),
                    alcohol_consumption=str(alcohol_consumption),
                    previous_surgeries=int(previous_surgeries),
                    sum_insured=int(sum_insured),
                    policy_term=int(policy_term),
                )

                estimated_annual_premium = predict_premium(pipeline, input_df)
                monthly_equivalent = estimated_annual_premium / 12.0
                term_estimates = predict_across_terms(pipeline, input_df)
                coverage_estimates = predict_across_coverage(pipeline, input_df)
                shap_res = compute_shap_contributions(pipeline, shap_artifacts, input_df)

                interval_html = ""
                if conformal_meta and "q_90" in conformal_meta:
                    q90 = float(conformal_meta["q_90"])
                    low90, high90 = compute_conformal_interval(estimated_annual_premium, q90)
                    emp_cov = conformal_meta.get("emp_coverage_90", 89.4)
                    interval_html = (
                        f'<div class="mc-interval-pill">'
                        f'90% Conformal Interval: {format_inr(low90, 2)} – {format_inr(high90, 2)} '
                        f'(±{format_inr(q90, 2)} · {emp_cov:.1f}% test coverage)'
                        f"</div>"
                    )

                st.markdown(
                    f"""
                    <div class="mc-result-hero">
                        <div class="mc-result-eyebrow">Estimated Annual Premium (Model Output)</div>
                        <div class="mc-result-price">
                            {format_inr(estimated_annual_premium, decimals=2)}
                            <span class="mc-result-unit">/ year</span>
                        </div>
                        {interval_html}
                        <div class="mc-result-meta">
                            Equivalent to ~<b>{format_inr(monthly_equivalent, decimals=0)}/month</b>
                            (annual ÷ 12, for orientation only)<br>
                            Coverage: <b>{format_inr(sum_insured, decimals=0)}</b> ({policy_term}-Year Term) ·
                            BMI: <b>{calculated_bmi:.2f} kg/m²</b> ({bmi_category(calculated_bmi)[0]})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.container(border=True):
                    st.markdown(
                        '<div class="mc-card-title">Prediction Breakdown &amp; Comparisons</div>'
                        '<div class="mc-card-sub">Inspect individual SHAP drivers, policy terms, and coverage tiers.</div>',
                        unsafe_allow_html=True,
                    )

                    active_flags = []
                    for label, val in [
                        ("Diabetes", diabetes),
                        ("Blood Pressure", blood_pressure),
                        ("Heart Disease", heart_disease),
                        ("Asthma", asthma),
                        ("Smoking", smoking),
                        ("Alcohol", alcohol_consumption),
                    ]:
                        if val == "Yes":
                            active_flags.append(f'<span class="mc-chip mc-chip-warn">{label}: Yes</span>')
                    if int(previous_surgeries) > 0:
                        active_flags.append(f'<span class="mc-chip mc-chip-warn">Surgeries: {int(previous_surgeries)}</span>')
                    if not active_flags:
                        active_flags.append('<span class="mc-chip mc-chip-ok">No declared conditions or smoking/alcohol flags</span>')

                    chips_html = (
                        f'<div class="mc-chips">'
                        f'<span class="mc-chip">Age {int(age)} · {gender}</span>'
                        f'<span class="mc-chip">{height_cm:.1f} cm / {weight_kg:.1f} kg</span>'
                        + "".join(active_flags)
                        + "</div>"
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)

                    tab_shap, tab_terms, tab_cover = st.tabs(
                        ["Individual SHAP", "Policy Terms (2–10 Yrs)", "Coverage Tiers (₹3L–₹20L)"]
                    )
                    with tab_shap:
                        if shap_res:
                            exp_val, contribs = shap_res
                            st.markdown(
                                render_shap_bars_html(exp_val, contribs, estimated_annual_premium),
                                unsafe_allow_html=True,
                            )
                            st.caption("SHAP explains how this model arrived at its estimate; it does not prove medical causation.")
                        else:
                            st.info("Run `python src/ml_pipeline.py` to generate SHAP explainer artifacts.")
                    with tab_terms:
                        term_items = [
                            (f"{t}-Year Term", term_estimates[t], t == int(policy_term))
                            for t in POLICY_TERM_OPTIONS
                        ]
                        st.markdown(render_comparison_bars_html(term_items), unsafe_allow_html=True)
                    with tab_cover:
                        cover_items = [
                            (f"{format_inr(c, decimals=0)} ({format_sum_insured_short(c)})", coverage_estimates[c], c == int(sum_insured))
                            for c in SUM_INSURED_OPTIONS
                        ]
                        st.markdown(render_comparison_bars_html(cover_items), unsafe_allow_html=True)

                st.info(
                    "**Model Estimate Disclaimer:** Trained on synthetic data. "
                    "Both point estimates and conformal intervals reflect synthetic model uncertainty—not an actual Indian insurer quotation."
                )


def render_model_performance_tab() -> None:
    """Tab 2: 7-Model CV Comparison, GridSearchCV Tuning & Untouched Test Metrics."""
    test_df = load_report_csv("test_metrics.csv")
    cv_df = load_report_csv("model_comparison.csv")
    tuning_df = load_report_csv("tuning_results.csv")
    alpha_df = load_report_csv("ridge_alpha_curve.csv")

    if test_df is not None and not test_df.empty:
        row = test_df.iloc[0]
        st.markdown(
            f"""
            <div class="mc-kpi-grid">
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Selected Model (Tuned)</div>
                    <div class="mc-kpi-val">{row.get("Model", "Ridge Regression")}</div>
                    <div class="mc-kpi-sub">Selected by lowest 5-fold CV MAE</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Test MAE / MedAE</div>
                    <div class="mc-kpi-val">{format_inr(row["MAE"], 2)}</div>
                    <div class="mc-kpi-sub">Median AE: {format_inr(row.get("MedAE", 0.0), 2)}</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Test RMSE / MAPE</div>
                    <div class="mc-kpi-val">{format_inr(row["RMSE"], 2)}</div>
                    <div class="mc-kpi-sub">MAPE: {row.get("MAPE", 0.0):.2f}%</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Test R² Score</div>
                    <div class="mc-kpi-val">{row["R2"]:.4f}</div>
                    <div class="mc-kpi-sub">Evaluated once on 1,000 test rows</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns([1.05, 1.0], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">7-Model 5-Fold Cross-Validation Comparison</div>'
                '<div class="mc-card-sub">Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fitted strictly inside each CV fold to avoid leakage.</div>',
                unsafe_allow_html=True,
            )
            if cv_df is not None:
                st.dataframe(cv_df.round(3), width="stretch", hide_index=True)
            cv_img = ASSETS_DIR / "model_cv_comparison.png"
            if cv_img.exists():
                st.image(str(cv_img), width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">GridSearchCV Hyperparameter Tuning</div>'
                '<div class="mc-card-sub">Tuned exclusively on the 4,000-row training split; the 1,000-row test set stayed untouched.</div>',
                unsafe_allow_html=True,
            )
            if tuning_df is not None:
                st.dataframe(tuning_df, width="stretch", hide_index=True)
            alpha_img = ASSETS_DIR / "ridge_alpha_tuning.png"
            if alpha_img.exists():
                st.image(str(alpha_img), width="stretch")
            if alpha_df is not None:
                with st.expander("View Ridge Alpha Curve Table (α ∈ {0.001 .. 100})"):
                    st.dataframe(alpha_df.round(4), width="stretch", hide_index=True)


def render_explainability_tab() -> None:
    """Tab 3: Global SHAP, Sample Waterfall & Permutation Importance."""
    shap_df = load_report_csv("shap_global_importance.csv")
    perm_df = load_report_csv("permutation_importance.csv")

    with st.container(border=True):
        st.markdown(
            '<div class="mc-card-title">Explainable AI (SHAP) Framework</div>'
            '<div class="mc-card-sub">Additive attribution: <b>f(x) = E[f(X)] + Σ φᵢ</b>, decomposing every prediction into baseline expectation plus feature contributions.</div>',
            unsafe_allow_html=True,
        )
        st.info(
            "**Interpretation Rule:** SHAP explains **how the trained Ridge model arrives at its prediction**—it does not establish real-world medical or actuarial causation."
        )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="mc-card-title">Global SHAP Summary Plot</div>', unsafe_allow_html=True)
            img = ASSETS_DIR / "shap_summary.png"
            if img.exists():
                st.image(str(img), width="stretch")
            if shap_df is not None:
                st.dataframe(shap_df.round(2), width="stretch", hide_index=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="mc-card-title">Sample Customer SHAP Waterfall &amp; Permutation Importance</div>', unsafe_allow_html=True)
            wf = ASSETS_DIR / "shap_waterfall_example.png"
            if wf.exists():
                st.image(str(wf), width="stretch")
            perm_img = ASSETS_DIR / "permutation_importance.png"
            if perm_img.exists():
                st.image(str(perm_img), width="stretch")
            if perm_df is not None:
                with st.expander("Permutation Importance Table"):
                    st.dataframe(perm_df.round(3), width="stretch", hide_index=True)


def render_eda_tab() -> None:
    """Tab 4: Dataset Analysis (EDA, Outliers, Multicollinearity VIF & Feature Ablation)."""
    eda = load_json_report("eda_summary.json")
    vif_df = load_report_csv("vif_multicollinearity.csv")
    feat_df = load_report_csv("feature_experiments.csv")

    if eda:
        ts = eda["target_stats"]
        st.markdown(
            f"""
            <div class="mc-kpi-grid">
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Dataset Shape</div>
                    <div class="mc-kpi-val">{eda["rows"]:,} × {eda["columns"]}</div>
                    <div class="mc-kpi-sub">{eda["missing_values"]} missing · {eda["duplicate_rows"]} duplicates</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Annual Premium Mean</div>
                    <div class="mc-kpi-val">{format_inr(ts["mean"], 2)}</div>
                    <div class="mc-kpi-sub">Median: {format_inr(ts["median"], 2)} (Skew: {ts["skewness"]:.2f})</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">Premium Range</div>
                    <div class="mc-kpi-val">{format_inr(ts["min"], 0)} – {format_inr(ts["max"], 0)}</div>
                    <div class="mc-kpi-sub">Std Dev: {format_inr(ts["std"], 2)}</div>
                </div>
                <div class="mc-kpi-card">
                    <div class="mc-kpi-label">IQR Upper Outliers</div>
                    <div class="mc-kpi-val">{ts["iqr_outlier_count"]} rows</div>
                    <div class="mc-kpi-sub">Above fence {format_inr(ts["upper_fence"], 0)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(
            '<div class="mc-card-title">Exploratory Data Analysis Overview</div>'
            '<div class="mc-card-sub">Distribution, age/BMI/coverage relationships, smoking/diabetes shifts, and Pearson correlation matrix (correlation does not imply causation).</div>',
            unsafe_allow_html=True,
        )
        eda_img = ASSETS_DIR / "eda_overview.png"
        if eda_img.exists():
            st.image(str(eda_img), width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">Multicollinearity Check (VIF on Training Numeric Features)</div>'
                '<div class="mc-card-sub">Because BMI = Weight / (Height/100)², height, weight, and BMI exhibit high VIF—making L2 regularization (Ridge) valuable for coefficient stability.</div>',
                unsafe_allow_html=True,
            )
            if vif_df is not None:
                st.dataframe(vif_df, width="stretch", hide_index=True)
    with c2:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">Feature Engineering &amp; Ablation (5-Fold CV)</div>'
                '<div class="mc-card-sub">Experimentally comparing all 14 features vs BMI-only, Height+Weight-only, pruned weak features, and interaction terms.</div>',
                unsafe_allow_html=True,
            )
            if feat_df is not None:
                st.dataframe(feat_df, width="stretch", hide_index=True)
            fab_img = ASSETS_DIR / "feature_ablation.png"
            if fab_img.exists():
                st.image(str(fab_img), width="stretch")


def render_reliability_tab() -> None:
    """Tab 5: Split Conformal Prediction Intervals, Residual Diagnostics & Subgroup Errors."""
    conf_df = load_report_csv("conformal_intervals.csv")
    age_err = load_report_csv("subgroup_errors_age.csv")
    cov_err = load_report_csv("subgroup_errors_coverage.csv")

    c1, c2 = st.columns([1.0, 1.1], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">Split Conformal Prediction Intervals</div>'
                '<div class="mc-card-sub">Calibrated on a 1,000-row calibration fold split from training data (`[ŷ - q, ŷ + q]`), then verified on the untouched 1,000-row test set.</div>',
                unsafe_allow_html=True,
            )
            if conf_df is not None:
                st.dataframe(conf_df, width="stretch", hide_index=True)
            conf_img = ASSETS_DIR / "conformal_intervals.png"
            if conf_img.exists():
                st.image(str(conf_img), width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown(
                '<div class="mc-card-title">Actual vs Predicted &amp; Residual Distribution</div>'
                '<div class="mc-card-sub">Checking homoscedasticity and error symmetry on the untouched test set.</div>',
                unsafe_allow_html=True,
            )
            res_img = ASSETS_DIR / "actual_vs_predicted_and_residuals.png"
            if res_img.exists():
                st.image(str(res_img), width="stretch")

    with st.container(border=True):
        st.markdown(
            '<div class="mc-card-title">Subgroup Error Analysis (Age Groups &amp; Coverage Tiers)</div>'
            '<div class="mc-card-sub">Evaluating MAE, Median AE, RMSE, and MAPE across slices of the untouched test set.</div>',
            unsafe_allow_html=True,
        )
        sub_img = ASSETS_DIR / "subgroup_error_analysis.png"
        if sub_img.exists():
            st.image(str(sub_img), width="stretch")
        sc1, sc2 = st.columns(2, gap="large")
        with sc1:
            if age_err is not None:
                st.markdown("**Error by Age Group**")
                st.dataframe(age_err.round(2), width="stretch", hide_index=True)
        with sc2:
            if cov_err is not None:
                st.markdown("**Error by Coverage Tier (`sum_insured`)**")
                st.dataframe(cov_err.round(2), width="stretch", hide_index=True)

    st.info(
        "**Research Limitations & Responsible Use:** The dataset is synthetic and omits real Indian underwriting factors "
        "(city/zone tiers, waiting periods, co-pay, GST, family floaters, and IRDAI actuarial filings). "
        "Conformal intervals quantify uncertainty under the synthetic distribution only—never treat outputs as real market quotations."
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def render_app() -> None:
    """Render the MedCostPredict Streamlit application."""
    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_SUBTITLE}",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🩺",
        layout="wide",
    )
    inject_custom_css()
    init_default_state()

    logo_uri = load_logo_data_uri(str(LOGO_PATH))
    if logo_uri:
        logo_markup = f'<img src="{logo_uri}" alt="MedCostPredict logo" />'
    else:
        logo_markup = (
            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<path d="M9 12h6"/><path d="M12 9v6"/></svg>'
        )

    st.markdown(
        f"""
        <div class="mc-hero">
            <div class="mc-hero-left">
                <div class="mc-hero-brand">
                    <div class="mc-hero-icon">{logo_markup}</div>
                    <h1 class="mc-hero-title">{APP_NAME}</h1>
                </div>
                <p class="mc-hero-sub">
                    {APP_SUBTITLE}. Enter individual health, lifestyle, and coverage details to
                    generate an illustrative annual premium estimate, uncertainty interval, and ML explanation.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(
            f"**Model file not found at:** `{MODEL_PATH}`\n\n"
            "Please run `python src/ml_pipeline.py` (or the Colab notebook) "
            "and ensure `best_health_insurance_model.joblib` is in `models/`."
        )
        st.stop()

    try:
        pipeline = load_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(
            f"Unable to load the saved model from `{MODEL_PATH}`.\n\n"
            f"Error details: `{exc}`\n\n"
            "Ensure Python and scikit-learn versions match the training environment."
        )
        st.stop()

    shap_artifacts = load_shap_artifacts(str(SHAP_ARTIFACTS_PATH))
    conformal_meta = load_conformal_metadata(str(CONFORMAL_META_PATH))

    tab_pred, tab_perf, tab_xai, tab_eda, tab_rel = st.tabs(
        [
            "1. Premium Prediction",
            "2. Model Performance",
            "3. Model Explainability (SHAP)",
            "4. Dataset Analysis (EDA)",
            "5. Prediction Reliability",
        ]
    )

    with tab_pred:
        render_prediction_tab(pipeline, shap_artifacts, conformal_meta)
    with tab_perf:
        render_model_performance_tab()
    with tab_xai:
        render_explainability_tab()
    with tab_eda:
        render_eda_tab()
    with tab_rel:
        render_reliability_tab()


if __name__ == "__main__":
    render_app()
