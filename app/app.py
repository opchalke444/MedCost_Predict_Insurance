"""MedCostPredict — Indian Individual Health Insurance Premium Estimator.

Educational Streamlit application that loads a fitted scikit-learn Pipeline
trained on synthetic Indian health-insurance data and estimates an annual
premium in Indian Rupees (INR). No login, database, or user-input storage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths and Training Schema Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_health_insurance_model.joblib"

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
# Pure Helpers (Formatting, BMI, Validation, DataFrame Construction, Predict)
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
    """Validate user inputs against physical constraints and training schema.

    Returns (errors, warnings). Errors block prediction; warnings alert the user
    when inputs lie outside the ranges represented in the synthetic dataset.
    """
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


# ---------------------------------------------------------------------------
# Cached Model Loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML pipeline...")
def load_model(model_path: str) -> Any:
    """Load and cache the fitted scikit-learn pipeline from disk."""
    return joblib.load(model_path)


# ---------------------------------------------------------------------------
# UI Styling & Visual Components
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean SaaS-grade styling for cards, typography, and responsiveness."""
    st.markdown(
        """
        <style>
        /* Layout & page rhythm */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        div[data-testid="InputInstructions"] {
            display: none !important;
        }

        /* Hero banner */
        .mc-hero {
            background: linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0D9488 100%);
            border-radius: 16px;
            padding: 1.6rem 1.85rem;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px -10px rgba(15, 23, 42, 0.35);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }
        .mc-hero-left {
            max-width: 860px;
        }
        .mc-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #CCFBF1;
            border-radius: 999px;
            padding: 0.22rem 0.72rem;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.55rem;
        }
        .mc-hero-title {
            font-size: 1.95rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            line-height: 1.15;
            margin: 0;
            color: #FFFFFF;
        }
        .mc-hero-sub {
            font-size: 0.98rem;
            color: #E2E8F0;
            margin: 0.35rem 0 0 0;
            line-height: 1.45;
        }

        /* Card & section titles */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .mc-card-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.15rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .mc-card-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin-bottom: 0.75rem;
        }

        /* Result hero card */
        .mc-result-hero {
            background: linear-gradient(145deg, #F0FDFA 0%, #FFFFFF 65%);
            border: 1.5px solid #99F6E4;
            border-radius: 16px;
            padding: 1.35rem 1.4rem;
            margin-bottom: 0.9rem;
        }
        .mc-result-eyebrow {
            font-size: 0.74rem;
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
            margin: 0.25rem 0 0.2rem 0;
        }
        .mc-result-unit {
            font-size: 0.95rem;
            font-weight: 500;
            color: #475569;
        }
        .mc-result-meta {
            font-size: 0.84rem;
            color: #475569;
            margin-top: 0.35rem;
        }

        /* BMI gauge bar */
        .mc-bmi-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-top: 0.4rem;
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
            font-size: 1.1rem;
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
            margin-top: 0.4rem;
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

        /* Term comparison mini grid */
        .mc-term-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.55rem;
            margin-top: 0.5rem;
        }
        .mc-term-tile {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.6rem 0.75rem;
        }
        .mc-term-tile.active {
            background: #F0FDFA;
            border-color: #0D9488;
        }
        .mc-term-yr {
            font-size: 0.74rem;
            font-weight: 600;
            color: #64748B;
        }
        .mc-term-val {
            font-size: 0.98rem;
            font-weight: 750;
            color: #0F172A;
            margin-top: 0.1rem;
        }

        /* Submit button styling */
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 12px !important;
            padding: 0.7rem 1.2rem !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            box-shadow: 0 4px 14px -4px rgba(13, 148, 136, 0.45);
        }

        @media (max-width: 768px) {
            .mc-hero {
                padding: 1.2rem 1.15rem;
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


def render_bmi_gauge_html(bmi: float, label_text: str) -> str:
    """Build an inline HTML/CSS BMI visual range bar (non-editable)."""
    cat, color = bmi_category(bmi)
    # Map BMI 12..42 onto 0%..100% bar position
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


def render_app() -> None:
    """Render the MedCostPredict Streamlit application."""
    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_SUBTITLE}",
        page_icon="🩺",
        layout="wide",
    )
    inject_custom_css()

    # A. Hero Header + Disclosure
    st.markdown(
        f"""
        <div class="mc-hero">
            <div class="mc-hero-left">
                <div class="mc-badge">Machine-learning demonstration using synthetic data</div>
                <h1 class="mc-hero-title">{APP_NAME}</h1>
                <p class="mc-hero-sub">
                    {APP_SUBTITLE}. Enter individual health, lifestyle, and coverage details to
                    generate an illustrative annual premium estimate in Indian Rupees (INR).
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check & load model
    if not MODEL_PATH.exists():
        st.error(
            f"**Model file not found at:** `{MODEL_PATH}`\n\n"
            "Please run the notebook "
            "(`notebooks/Indian_Health_Insurance_Premium_Prediction_Colab.ipynb`) from top to "
            "bottom and copy `best_health_insurance_model.joblib` into the `models/` directory."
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

    # Main 2-column workspace: Inputs (left) | Estimate & Breakdown (right)
    input_col, output_col = st.columns([1.22, 1.0], gap="large")

    with input_col:
        with st.form(
            "medcost_estimator_form",
            clear_on_submit=False,
            enter_to_submit=False,
            border=False,
        ):
            # B. Personal Details Card
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title">1. Personal &amp; Body Metrics</div>'
                    '<div class="mc-card-sub">BMI is calculated automatically from height and weight—no manual entry needed.</div>',
                    unsafe_allow_html=True,
                )
                p_c1, p_c2 = st.columns([1, 1.35])
                with p_c1:
                    age = st.number_input(
                        "Age (years)",
                        min_value=1,
                        max_value=120,
                        value=35,
                        step=1,
                        help="Synthetic dataset range: 18 to 75 years.",
                    )
                with p_c2:
                    gender = st.segmented_control(
                        "Gender",
                        options=GENDER_OPTIONS,
                        default="Male",
                        selection_mode="single",
                    )

                p_c3, p_c4 = st.columns(2)
                with p_c3:
                    height_cm = st.number_input(
                        "Height (cm)",
                        min_value=1.0,
                        max_value=250.0,
                        value=168.0,
                        step=0.5,
                        format="%.1f",
                        help="Synthetic dataset range: 140.0 to 195.0 cm.",
                    )
                with p_c4:
                    weight_kg = st.number_input(
                        "Weight (kg)",
                        min_value=1.0,
                        max_value=300.0,
                        value=68.0,
                        step=0.5,
                        format="%.1f",
                        help="Synthetic dataset range: 35.0 to 119.4 kg.",
                    )

                preview_bmi = calculate_bmi(height_cm, weight_kg)
                st.markdown(
                    render_bmi_gauge_html(preview_bmi, "Auto-Calculated BMI (read-only)"),
                    unsafe_allow_html=True,
                )

            # C & D. Health Indicators & Lifestyle Card
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title">2. Health Indicators &amp; Lifestyle</div>'
                    '<div class="mc-card-sub">Select conditions and habits matching your profile.</div>',
                    unsafe_allow_html=True,
                )
                h_c1, h_c2, h_c3 = st.columns(3)
                with h_c1:
                    diabetes = st.segmented_control(
                        "Diabetes",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_diabetes",
                    )
                    asthma = st.segmented_control(
                        "Asthma",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_asthma",
                    )
                with h_c2:
                    blood_pressure = st.segmented_control(
                        "Blood Pressure",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_bp",
                    )
                    smoking = st.segmented_control(
                        "Smoking",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_smoking",
                    )
                with h_c3:
                    heart_disease = st.segmented_control(
                        "Heart Disease",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_heart",
                    )
                    alcohol_consumption = st.segmented_control(
                        "Alcohol Consumption",
                        options=YES_NO_OPTIONS,
                        default="No",
                        selection_mode="single",
                        key="ctrl_alcohol",
                    )

                previous_surgeries = st.number_input(
                    "Previous Surgeries",
                    min_value=0,
                    max_value=20,
                    value=0,
                    step=1,
                    help="Non-negative whole number. Synthetic dataset range: 0 to 3.",
                )

            # E. Policy & Coverage Card
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title">3. Policy &amp; Coverage</div>'
                    '<div class="mc-card-sub">Sum insured is the coverage cap, not the annual premium.</div>',
                    unsafe_allow_html=True,
                )
                sum_insured = st.segmented_control(
                    "Sum Insured (Coverage in INR)",
                    options=SUM_INSURED_OPTIONS,
                    default=500000,
                    format_func=format_sum_insured_short,
                    selection_mode="single",
                    key="ctrl_sum_insured",
                )
                policy_term = st.segmented_control(
                    "Policy Term",
                    options=POLICY_TERM_OPTIONS,
                    default=3,
                    format_func=lambda y: f"{y} Years",
                    selection_mode="single",
                    key="ctrl_policy_term",
                )

            submitted = st.form_submit_button(
                "Estimate Annual Premium",
                type="primary",
                use_container_width=True,
            )

    # Right column: Result & Contextual Breakdown
    with output_col:
        if not submitted:
            with st.container(border=True):
                st.markdown(
                    '<div class="mc-card-title">Ready to Estimate</div>'
                    '<div class="mc-card-sub">Configure your profile on the left and press <b>Estimate Annual Premium</b>.</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    """
                    <div class="mc-result-hero">
                        <div class="mc-result-eyebrow">What You Will Get</div>
                        <div class="mc-result-price">₹ — — <span class="mc-result-unit">/ year</span></div>
                        <div class="mc-result-meta">
                            • Instant annual premium estimate in INR<br>
                            • Auto-computed BMI &amp; WHO reference band<br>
                            • Side-by-side comparison across 2, 3, 5, and 10-year terms
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(
                    "**Synthetic Data Notice:** This application demonstrates a scikit-learn "
                    "pipeline trained on 5,000 synthetic Indian health-insurance records. "
                    "It does not store user answers and is not an insurer quotation."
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

                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="mc-result-hero" style="margin-bottom:0;">
                            <div class="mc-result-eyebrow">Estimated Annual Premium (Model Output)</div>
                            <div class="mc-result-price">
                                {format_inr(estimated_annual_premium, decimals=2)}
                                <span class="mc-result-unit">/ year</span>
                            </div>
                            <div class="mc-result-meta">
                                Equivalent to ~<b>{format_inr(monthly_equivalent, decimals=0)}/month</b>
                                (annual ÷ 12, for orientation only) · Coverage: <b>{format_inr(sum_insured, decimals=0)}</b> ({policy_term}-Year Term) · BMI: <b>{calculated_bmi:.2f} kg/m²</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Active profile & policy-term comparison card
                with st.container(border=True):
                    st.markdown(
                        '<div class="mc-card-title">Profile Factors &amp; Term Comparison</div>'
                        '<div class="mc-card-sub">Same individual evaluated across all four dataset policy terms.</div>',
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

                    tiles_html = '<div class="mc-term-grid">'
                    for t in POLICY_TERM_OPTIONS:
                        active_cls = " active" if t == int(policy_term) else ""
                        tag = " (Selected)" if t == int(policy_term) else ""
                        tiles_html += (
                            f'<div class="mc-term-tile{active_cls}">'
                            f'<div class="mc-term-yr">{t}-Year Term{tag}</div>'
                            f'<div class="mc-term-val">{format_inr(term_estimates[t], decimals=2)}/yr</div>'
                            f"</div>"
                        )
                    tiles_html += "</div>"
                    st.markdown(tiles_html, unsafe_allow_html=True)

                st.info(
                    "**Model Estimate Disclaimer:** Trained on synthetic data. "
                    "Not an actual Indian insurer quotation, underwriting decision, or guaranteed premium."
                )

    # Bottom Expandable Documentation & Footer
    with st.expander("How MedCostPredict Works · Model Metrics & Limitations"):
        exp_c1, exp_c2 = st.columns(2, gap="large")
        with exp_c1:
            st.markdown(
                """
                **Model Selection & Pipeline**
                - **Pipeline:** `SimpleImputer` + `StandardScaler` (numeric) and `SimpleImputer` + `OneHotEncoder` (categorical) paired with **Ridge Regression** (`alpha=1.0`).
                - **Selection Criterion:** Lowest 5-fold cross-validation MAE (`₹467.07`) among Ridge Regression, Gradient Boosting (`₹536.69`), Random Forest (`₹620.76`), and KNN Regressor (`₹930.44`).
                - **Untouched Test Set (1,000 rows):** MAE `₹484.23`, RMSE `₹601.48`, R² `0.9646`.
                """
            )
        with exp_c2:
            st.markdown(
                """
                **Important Concepts & Responsible Use**
                - **Annual Premium:** Yearly estimated cost (`annual_premium`), not total multi-year outlay.
                - **Sum Insured:** Coverage cap (`₹3L`–`₹20L`), not the premium.
                - **Synthetic Data Limitation:** Patterns reflect illustrative synthetic data assumptions, not real-world IRDAI tariffs or insurer underwriting rules.
                - **Privacy:** Zero login, zero database, and zero logging of health answers.
                """
            )

    st.caption(
        f"{APP_NAME} · Machine-learning demonstration using synthetic data · "
        "Educational use only · No guarantee of insurance eligibility, coverage, or actual premium."
    )


if __name__ == "__main__":
    render_app()
