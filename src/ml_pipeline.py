"""Modular 8-Phase ML Experimentation, Tuning, SHAP & Conformal Pipeline.

Preserves the original Colab notebook and source CSV unchanged while
running reproducible experiments for:
  Phase 1: Exploratory Data Analysis & Outlier Detection
  Phase 2: Feature Engineering, VIF Multicollinearity & Ablation Experiments
  Phase 3: 7-Model 5-Fold Cross-Validation Comparison (including Dummy & Lasso)
  Phase 4: Leak-Free GridSearchCV Hyperparameter Tuning
  Phase 5: Untouched Test-Set Evaluation (MAE, MedAE, RMSE, MAPE, R²) & Subgroups
  Phase 6: Explainable AI (Global & Local SHAP Values + Waterfall Plot)
  Phase 7: Split Conformal Prediction Intervals (80% / 90% / 95% Coverage)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "indian_individual_health_insurance_5000.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"


def safe_mape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Compute Mean Absolute Percentage Error (%) safely excluding zero targets."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    nonzero = np.abs(yt) > 1e-8
    if not np.any(nonzero):
        return 0.0
    return float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0)


def build_preprocessor(X_df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create leak-free preprocessing ColumnTransformer for numeric & categorical columns."""
    categorical_features = X_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical_features = [c for c in X_df.columns if c not in categorical_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor, numerical_features, categorical_features


def load_and_prepare_data() -> pd.DataFrame:
    """Load dataset and deterministically recompute BMI from height and weight."""
    df = pd.read_csv(DATA_PATH)
    numeric_cols = [
        "age",
        "height_cm",
        "weight_kg",
        "bmi",
        "previous_surgeries",
        "sum_insured",
        "policy_term",
        "annual_premium",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["bmi"] = df["weight_kg"] / ((df["height_cm"] / 100.0) ** 2)
    return df


# ---------------------------------------------------------------------------
# Phase 1: Exploratory Data Analysis & Outlier Detection
# ---------------------------------------------------------------------------
def run_phase1_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA statistics, IQR outlier counts, correlations, and save EDA figure."""
    q1 = float(df["annual_premium"].quantile(0.25))
    q3 = float(df["annual_premium"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outlier_mask = (df["annual_premium"] < lower_fence) | (df["annual_premium"] > upper_fence)

    num_corr = df.select_dtypes(include=[np.number]).corr()["annual_premium"].drop("annual_premium")
    corr_dict = {k: round(float(v), 4) for k, v in num_corr.sort_values(ascending=False).items()}

    condition_deltas = {}
    for col in ["diabetes", "blood_pressure", "heart_disease", "asthma", "smoking", "alcohol_consumption"]:
        grp = df.groupby(col)["annual_premium"].mean()
        condition_deltas[col] = {
            "No": round(float(grp.get("No", 0.0)), 2),
            "Yes": round(float(grp.get("Yes", 0.0)), 2),
            "diff": round(float(grp.get("Yes", 0.0) - grp.get("No", 0.0)), 2),
        }

    eda_summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_stats": {
            "mean": round(float(df["annual_premium"].mean()), 2),
            "median": round(float(df["annual_premium"].median()), 2),
            "std": round(float(df["annual_premium"].std()), 2),
            "min": round(float(df["annual_premium"].min()), 2),
            "max": round(float(df["annual_premium"].max()), 2),
            "skewness": round(float(df["annual_premium"].skew()), 4),
            "iqr": round(iqr, 2),
            "iqr_outlier_count": int(outlier_mask.sum()),
            "upper_fence": round(upper_fence, 2),
        },
        "numeric_correlations_with_target": corr_dict,
        "condition_mean_premiums": condition_deltas,
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    # Multi-panel EDA overview figure
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))

    sns.histplot(df["annual_premium"], kde=True, color="#0D9488", bins=30, ax=axes[0, 0])
    axes[0, 0].set_title("Target: Annual Premium Distribution", fontweight="bold")
    axes[0, 0].set_xlabel("Annual Premium (₹)")

    sns.scatterplot(data=df.sample(1200, random_state=RANDOM_STATE), x="age", y="annual_premium", alpha=0.45, s=18, color="#0F766E", ax=axes[0, 1])
    axes[0, 1].set_title("Age vs Annual Premium", fontweight="bold")
    axes[0, 1].set_xlabel("Age (years)")
    axes[0, 1].set_ylabel("Annual Premium (₹)")

    sns.boxplot(data=df, x="sum_insured", y="annual_premium", color="#14B8A6", ax=axes[0, 2])
    axes[0, 2].set_title("Sum Insured vs Annual Premium", fontweight="bold")
    axes[0, 2].set_xlabel("Sum Insured (INR)")
    axes[0, 2].set_ylabel("Annual Premium (₹)")
    axes[0, 2].tick_params(axis="x", rotation=20)

    sns.scatterplot(data=df.sample(1200, random_state=RANDOM_STATE), x="bmi", y="annual_premium", alpha=0.45, s=18, color="#0284C7", ax=axes[1, 0])
    axes[1, 0].set_title("BMI vs Annual Premium", fontweight="bold")
    axes[1, 0].set_xlabel("BMI (kg/m²)")
    axes[1, 0].set_ylabel("Annual Premium (₹)")

    sns.boxplot(data=df, x="smoking", y="annual_premium", hue="diabetes", palette=["#94A3B8", "#0D9488"], ax=axes[1, 1])
    axes[1, 1].set_title("Smoking & Diabetes vs Premium", fontweight="bold")
    axes[1, 1].set_xlabel("Smoking Status")
    axes[1, 1].set_ylabel("Annual Premium (₹)")

    corr_mat = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 2], cbar=False, annot_kws={"size": 8})
    axes[1, 2].set_title("Numeric Correlation Matrix", fontweight="bold")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_overview.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return eda_summary


# ---------------------------------------------------------------------------
# Phase 2: Feature Engineering, VIF Multicollinearity & Ablation Experiments
# ---------------------------------------------------------------------------
def compute_vif_table(X_train: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) on training numeric features."""
    num_df = X_train.select_dtypes(include=[np.number]).copy()
    cols = num_df.columns.tolist()
    vals = StandardScaler().fit_transform(num_df)
    vif_rows = []
    for idx, col in enumerate(cols):
        y_col = vals[:, idx]
        X_other = np.delete(vals, idx, axis=1)
        reg = LinearRegression().fit(X_other, y_col)
        r2 = float(reg.score(X_other, y_col))
        vif = 1.0 / max(1.0 - r2, 1e-8)
        vif_rows.append({"feature": col, "R2_with_other_features": round(r2, 4), "VIF": round(vif, 2)})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    vif_df.to_csv(REPORTS_DIR / "vif_multicollinearity.csv", index=False)
    return vif_df


def run_phase2_feature_experiments(X_train: pd.DataFrame, y_train: pd.Series, cv: KFold) -> pd.DataFrame:
    """Evaluate feature subsets via 5-fold CV Ridge Regression on the training split."""
    experiments: dict[str, pd.DataFrame] = {
        "All 14 Features (Height + Weight + BMI)": X_train.copy(),
        "BMI Only (Drop Height & Weight)": X_train.drop(columns=["height_cm", "weight_kg"]),
        "Height + Weight Only (Drop BMI)": X_train.drop(columns=["bmi"]),
        "Pruned Weak Features (Drop Gender & Asthma)": X_train.drop(columns=["gender", "asthma"]),
    }

    # Engineered interaction set
    X_eng = X_train.copy()
    X_eng["age_x_bmi"] = X_eng["age"] * X_eng["bmi"]
    X_eng["risk_count"] = (
        (X_eng["diabetes"] == "Yes").astype(int)
        + (X_eng["blood_pressure"] == "Yes").astype(int)
        + (X_eng["heart_disease"] == "Yes").astype(int)
        + (X_eng["asthma"] == "Yes").astype(int)
        + (X_eng["smoking"] == "Yes").astype(int)
    )
    experiments["Engineered (+ Age×BMI + Risk Count)"] = X_eng

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    rows = []
    for label, X_sub in experiments.items():
        pre, _, _ = build_preprocessor(X_sub)
        pipe = Pipeline([("preprocessor", pre), ("model", Ridge(alpha=1.0))])
        scores = cross_validate(pipe, X_sub, y_train, cv=cv, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "Feature Set": label,
                "Feature Count": X_sub.shape[1],
                "CV MAE": round(float(-scores["test_MAE"].mean()), 2),
                "CV RMSE": round(float(-scores["test_RMSE"].mean()), 2),
                "CV R2": round(float(scores["test_R2"].mean()), 5),
            }
        )
    exp_df = pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True)
    exp_df.to_csv(REPORTS_DIR / "feature_experiments.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    colors = ["#0D9488" if i == 0 else "#64748B" for i in range(len(exp_df))]
    sns.barplot(data=exp_df, y="Feature Set", x="CV MAE", hue="Feature Set", palette=colors, legend=False, ax=ax)
    ax.set_title("Feature Engineering & Multicollinearity Ablation (5-Fold CV MAE)", fontweight="bold")
    ax.set_xlabel("Mean 5-Fold CV MAE (₹) — Lower is Better")
    ax.set_ylabel("")
    for i, v in enumerate(exp_df["CV MAE"]):
        ax.text(v + 4, i, f"₹{v:,.2f}", va="center", fontsize=9)
    ax.set_xlim(0, exp_df["CV MAE"].max() * 1.15)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "feature_ablation.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return exp_df


# ---------------------------------------------------------------------------
# Phase 3 & 4: 7-Model Comparison + GridSearchCV Tuning
# ---------------------------------------------------------------------------
def run_phase3_model_comparison(X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer, cv: KFold) -> pd.DataFrame:
    """Compare 7 regressors (Dummy, Linear, Ridge, Lasso, RF, GB, KNN) via 5-fold CV."""
    candidates = {
        "Dummy Regressor": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=7, weights="distance"),
    }
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    rows = []
    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "Model": name,
                "MAE": float(-scores["test_MAE"].mean()),
                "MSE": float(-scores["test_MSE"].mean()),
                "RMSE": float(-scores["test_RMSE"].mean()),
                "R2": float(scores["test_R2"].mean()),
            }
        )
    cv_df = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    cv_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Update CV comparison plot for all 7 models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    best_name = cv_df.iloc[0]["Model"]
    colors = ["#0D9488" if m == best_name else ("#CBD5E1" if "Dummy" in m else "#64748B") for m in cv_df["Model"]]
    sns.barplot(data=cv_df, y="Model", x="MAE", hue="Model", palette=colors, legend=False, ax=axes[0])
    axes[0].set_title("5-Fold CV MAE Across 7 Models (Lower is Better)", fontweight="bold")
    axes[0].set_xlabel("Mean CV MAE (₹)")
    axes[0].set_ylabel("")
    for i, v in enumerate(cv_df["MAE"]):
        axes[0].text(v + 30, i, f"₹{v:,.1f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, cv_df["MAE"].max() * 1.2)

    sns.barplot(data=cv_df, y="Model", x="R2", hue="Model", palette=colors, legend=False, ax=axes[1])
    axes[1].set_title("5-Fold CV R² Across 7 Models (Higher is Better)", fontweight="bold")
    axes[1].set_xlabel("Mean CV R²")
    axes[1].set_ylabel("")
    for i, v in enumerate(cv_df["R2"]):
        axes[1].text(max(0.0, v) + 0.015, i, f"{v:.4f}", va="center", fontsize=8.5)
    axes[1].set_xlim(min(0.0, cv_df["R2"].min() - 0.05), 1.12)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "model_cv_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return cv_df


def run_phase4_tuning(
    X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer, cv: KFold
) -> tuple[pd.DataFrame, Pipeline, str]:
    """Run leak-free GridSearchCV for Ridge, Lasso, Random Forest, and Gradient Boosting."""
    grids = {
        "Ridge Regression": (
            Ridge(),
            {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "Lasso Regression": (
            Lasso(max_iter=10000, random_state=RANDOM_STATE),
            {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 150, 250],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 10, 16],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
    }

    tuning_rows = []
    best_pipelines: dict[str, Pipeline] = {}
    ridge_alpha_df = None

    for name, (est, param_grid) in grids.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring={
                "MAE": "neg_mean_absolute_error",
                "RMSE": "neg_root_mean_squared_error",
                "R2": "r2",
            },
            refit="MAE",
            n_jobs=1,
        )
        gs.fit(X_train, y_train)
        best_idx = gs.best_index_
        tuning_rows.append(
            {
                "Model": name,
                "Best Params": json.dumps({k.replace("model__", ""): v for k, v in gs.best_params_.items()}),
                "Tuned CV MAE": round(float(-gs.cv_results_["mean_test_MAE"][best_idx]), 2),
                "Tuned CV RMSE": round(float(-gs.cv_results_["mean_test_RMSE"][best_idx]), 2),
                "Tuned CV R2": round(float(gs.cv_results_["mean_test_R2"][best_idx]), 5),
            }
        )
        best_pipelines[name] = gs.best_estimator_

        if name == "Ridge Regression":
            ridge_alpha_df = pd.DataFrame(
                {
                    "alpha": [p["model__alpha"] for p in gs.cv_results_["params"]],
                    "CV MAE": [-m for m in gs.cv_results_["mean_test_MAE"]],
                    "CV RMSE": [-r for r in gs.cv_results_["mean_test_RMSE"]],
                    "CV R2": list(gs.cv_results_["mean_test_R2"]),
                }
            ).sort_values("alpha")
            ridge_alpha_df.to_csv(REPORTS_DIR / "ridge_alpha_curve.csv", index=False)

    tuning_df = pd.DataFrame(tuning_rows).sort_values("Tuned CV MAE").reset_index(drop=True)
    tuning_df.to_csv(REPORTS_DIR / "tuning_results.csv", index=False)

    if ridge_alpha_df is not None:
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ax.plot(ridge_alpha_df["alpha"], ridge_alpha_df["CV MAE"], marker="o", linewidth=2.2, color="#0D9488")
        ax.set_xscale("log")
        ax.set_title("Ridge Regression Hyperparameter Tuning (5-Fold CV MAE vs Alpha)", fontweight="bold")
        ax.set_xlabel("Regularization Strength (alpha, log scale)")
        ax.set_ylabel("Mean 5-Fold CV MAE (₹)")
        for _, r in ridge_alpha_df.iterrows():
            ax.annotate(f"₹{r['CV MAE']:.2f}", (r["alpha"], r["CV MAE"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "ridge_alpha_tuning.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    winning_name = str(tuning_df.iloc[0]["Model"])
    return tuning_df, best_pipelines[winning_name], winning_name


# ---------------------------------------------------------------------------
# Phase 5: Untouched Test-Set Evaluation & Subgroup Error Analysis
# ---------------------------------------------------------------------------
def run_phase5_evaluation(
    best_pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, winning_name: str
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate winning pipeline once on untouched test set + subgroup errors."""
    y_pred = best_pipeline.predict(X_test)
    test_metrics = {
        "Model": winning_name,
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "MedAE": float(median_absolute_error(y_test, y_pred)),
        "MSE": float(mean_squared_error(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAPE": safe_mape(y_test, y_pred),
        "R2": float(r2_score(y_test, y_pred)),
    }
    pd.DataFrame([test_metrics]).to_csv(REPORTS_DIR / "test_metrics.csv", index=False)

    # Subgroup error analysis
    eval_df = X_test.copy()
    eval_df["actual"] = y_test.values
    eval_df["predicted"] = y_pred
    eval_df["abs_error"] = np.abs(eval_df["actual"] - eval_df["predicted"])
    eval_df["sq_error"] = (eval_df["actual"] - eval_df["predicted"]) ** 2
    eval_df["ape"] = np.where(np.abs(eval_df["actual"]) > 1e-8, (eval_df["abs_error"] / eval_df["actual"]) * 100.0, 0.0)
    eval_df["age_group"] = pd.cut(
        eval_df["age"], bins=[17, 30, 45, 60, 75], labels=["18–30 yrs", "31–45 yrs", "46–60 yrs", "61–75 yrs"]
    )

    age_err = (
        eval_df.groupby("age_group", observed=False)
        .agg(
            count=("abs_error", "count"),
            MAE=("abs_error", "mean"),
            MedAE=("abs_error", "median"),
            RMSE=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
            MAPE=("ape", "mean"),
        )
        .reset_index()
    )
    age_err.to_csv(REPORTS_DIR / "subgroup_errors_age.csv", index=False)

    cov_err = (
        eval_df.groupby("sum_insured")
        .agg(
            count=("abs_error", "count"),
            MAE=("abs_error", "mean"),
            MedAE=("abs_error", "median"),
            RMSE=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
            MAPE=("ape", "mean"),
        )
        .reset_index()
    )
    cov_err.to_csv(REPORTS_DIR / "subgroup_errors_coverage.csv", index=False)

    # Actual vs Predicted + Residuals plot
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].scatter(y_test, y_pred, alpha=0.5, s=22, color="#0D9488", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "--", color="#0F172A", linewidth=1.5, label="Ideal (y = x)")
    axes[0].set_title(f"Actual vs Predicted ({winning_name}, Test R² = {test_metrics['R2']:.4f})", fontweight="bold")
    axes[0].set_xlabel("Actual Annual Premium (₹)")
    axes[0].set_ylabel("Predicted Annual Premium (₹)")
    axes[0].legend()

    sns.histplot(residuals, kde=True, color="#0F766E", ax=axes[1], bins=28)
    axes[1].axvline(0, color="#0F172A", linestyle="--", linewidth=1.4)
    axes[1].set_title("Test-Set Residual Distribution (Actual − Predicted)", fontweight="bold")
    axes[1].set_xlabel("Residual (₹)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "actual_vs_predicted_and_residuals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Subgroup error comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    sns.barplot(data=age_err, x="age_group", y="MAE", color="#0D9488", ax=axes[0])
    axes[0].set_title("Test Error (MAE) Across Age Groups", fontweight="bold")
    axes[0].set_xlabel("Age Group")
    axes[0].set_ylabel("MAE (₹)")
    for i, v in enumerate(age_err["MAE"]):
        axes[0].text(i, v + 8, f"₹{v:.0f}", ha="center", fontsize=8.5)

    cov_plot = cov_err.copy()
    cov_plot["label"] = cov_plot["sum_insured"].apply(lambda v: f"₹{int(v)//100000}L")
    sns.barplot(data=cov_plot, x="label", y="MAE", color="#0284C7", ax=axes[1])
    axes[1].set_title("Test Error (MAE) Across Coverage Tiers", fontweight="bold")
    axes[1].set_xlabel("Sum Insured")
    axes[1].set_ylabel("MAE (₹)")
    for i, v in enumerate(cov_plot["MAE"]):
        axes[1].text(i, v + 8, f"₹{v:.0f}", ha="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "subgroup_error_analysis.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Permutation importance on untouched test set
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="neg_mean_absolute_error", n_jobs=1
    )
    imp_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    imp_sorted = imp_df.sort_values("importance_mean", ascending=True)
    bar_colors = ["#0D9488" if v > 200 else "#64748B" for v in imp_sorted["importance_mean"]]
    ax.barh(imp_sorted["feature"], imp_sorted["importance_mean"], xerr=imp_sorted["importance_std"], color=bar_colors, capsize=3)
    ax.set_title("Permutation Importance on Untouched Test Set (10 Repeats)", fontweight="bold")
    ax.set_xlabel("Mean Increase in MAE When Feature Shuffled (₹)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "permutation_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return test_metrics, age_err, cov_err


# ---------------------------------------------------------------------------
# Phase 6: Explainable AI (SHAP Global + Individual Waterfall)
# ---------------------------------------------------------------------------
def _map_transformed_to_original(
    preprocessor: ColumnTransformer, original_columns: list[str]
) -> tuple[list[str], dict[str, list[int]]]:
    """Map transformed ColumnTransformer output indices back to original feature names."""
    num_cols = list(preprocessor.transformers_[0][2])
    cat_cols = list(preprocessor.transformers_[1][2])
    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]

    feature_names_out: list[str] = []
    group_indices: dict[str, list[int]] = {col: [] for col in original_columns}

    idx = 0
    for col in num_cols:
        feature_names_out.append(col)
        group_indices[col].append(idx)
        idx += 1

    for col, cats in zip(cat_cols, ohe.categories_):
        for cat_val in cats:
            feature_names_out.append(f"{col}={cat_val}")
            group_indices[col].append(idx)
            idx += 1

    return feature_names_out, group_indices


def run_phase6_shap(
    best_pipeline: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame
) -> pd.DataFrame:
    """Compute SHAP global summary, single-customer waterfall plot, and save live explainer metadata."""
    preprocessor: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    estimator = best_pipeline.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    orig_cols = list(X_train.columns)
    trans_names, group_indices = _map_transformed_to_original(preprocessor, orig_cols)

    # Use SHAP LinearExplainer for linear models, TreeExplainer for tree ensembles
    if hasattr(estimator, "coef_"):
        masker = shap.maskers.Independent(X_train_t, max_samples=len(X_train_t))
        explainer = shap.LinearExplainer(estimator, masker)
        shap_vals_t = np.asarray(explainer.shap_values(X_test_t))
        expected_val = float(np.asarray(explainer.expected_value).ravel()[0])
        bg_mean_t = np.mean(X_train_t, axis=0)
        coef = np.asarray(estimator.coef_, dtype=float)
    else:
        explainer = shap.Explainer(estimator, X_train_t)
        exp_obj = explainer(X_test_t)
        shap_vals_t = np.asarray(exp_obj.values)
        expected_val = float(np.asarray(exp_obj.base_values).ravel()[0])
        bg_mean_t = np.mean(X_train_t, axis=0)
        coef = None

    # Aggregate transformed SHAP values back to the 14 original features (exact additivity)
    shap_orig = np.zeros((X_test_t.shape[0], len(orig_cols)), dtype=float)
    for j, col in enumerate(orig_cols):
        idxs = group_indices[col]
        shap_orig[:, j] = shap_vals_t[:, idxs].sum(axis=1)

    shap_global_df = pd.DataFrame(
        {
            "feature": orig_cols,
            "mean_abs_shap": np.mean(np.abs(shap_orig), axis=0),
            "mean_shap": np.mean(shap_orig, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_global_df.to_csv(REPORTS_DIR / "shap_global_importance.csv", index=False)

    # Global SHAP Summary Plot (top 14 original features)
    plt.figure(figsize=(9.5, 5.5))
    # Build numeric matrix for beeswarm coloring where numeric features keep values and categoricals use encoded binary/ordinal display
    X_disp = X_test.copy()
    for col in X_disp.select_dtypes(include=["object", "category"]).columns:
        X_disp[col] = pd.Categorical(X_disp[col]).codes
    shap.summary_plot(shap_orig, X_disp, feature_names=orig_cols, show=False, plot_size=(9.5, 5.5))
    plt.title("SHAP Summary Plot (Feature Impact on Predicted Annual Premium)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "shap_summary.png", dpi=170, bbox_inches="tight")
    plt.close("all")

    # Individual Waterfall Plot for test customer #0 (clean non-overlapping layout)
    row0 = X_test.iloc[0]
    vals0 = shap_orig[0]
    order_desc = np.argsort(np.abs(vals0))[::-1]
    top_k = 9
    top_idxs = order_desc[:top_k]
    other_idxs = order_desc[top_k:]

    items = []
    for idx in top_idxs:
        col = orig_cols[idx]
        raw = row0[col]
        raw_str = f"{raw:.2f}" if isinstance(raw, (float, np.floating)) else str(raw)
        items.append((f"{col} = {raw_str}", float(vals0[idx])))
    if len(other_idxs) > 0:
        items.append((f"{len(other_idxs)} other features", float(np.sum(vals0[other_idxs]))))

    # Plot bottom-to-top: smallest magnitude at bottom -> largest at top, matching SHAP convention
    items_plot = list(reversed(items))
    cum_starts = []
    running = expected_val
    for _, phi in items_plot:
        cum_starts.append(running)
        running += phi
    final_fx = running

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    y_pos = np.arange(len(items_plot))
    bar_h = 0.62

    all_x = [expected_val, final_fx]
    for i, ((lbl, phi), start) in enumerate(zip(items_plot, cum_starts)):
        end = start + phi
        all_x.extend([start, end])
        left = min(start, end)
        width = abs(phi)
        color = "#E11D48" if phi >= 0 else "#0284C7"
        ax.barh(i, width, left=left, height=bar_h, color=color, edgecolor="none", zorder=3)
        if i < len(items_plot) - 1:
            ax.plot([end, end], [i + bar_h / 2, i + 1 - bar_h / 2], color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)

    x_min, x_max = min(all_x), max(all_x)
    x_span = max(x_max - x_min, 1000.0)
    ax.set_xlim(x_min - 0.24 * x_span, x_max + 0.22 * x_span)

    for i, ((_, phi), start) in enumerate(zip(items_plot, cum_starts)):
        end = start + phi
        sign = "+" if phi >= 0 else "-"
        txt = f"{sign}₹{abs(phi):,.2f}"
        color = "#BE123C" if phi >= 0 else "#0369A1"
        if abs(phi) > 0.20 * x_span:
            ax.text((start + end) / 2.0, i, txt, va="center", ha="center", color="#FFFFFF", fontweight="bold", fontsize=9.2, zorder=4)
        elif phi >= 0:
            ax.text(end + 0.015 * x_span, i, txt, va="center", ha="left", color=color, fontweight="bold", fontsize=9.0, zorder=4)
        else:
            ax.text(end - 0.015 * x_span, i, txt, va="center", ha="right", color=color, fontweight="bold", fontsize=9.0, zorder=4)

    ax.axvline(expected_val, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax.axvline(final_fx, color="#0F172A", linestyle="--", linewidth=1.2, zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _ in items_plot], fontsize=9.8, color="#1E293B")
    ax.set_xlabel(f"Predicted Annual Premium (₹)   |   Baseline E[f(X)] = ₹{expected_val:,.2f}  →  f(x) = ₹{final_fx:,.2f}", fontsize=9.8, fontweight="semibold", labelpad=8)
    ax.set_title("SHAP Waterfall Explanation — Sample Test Customer #0", fontweight="bold", pad=14)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "shap_waterfall_example.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # Persist lightweight exact explainer metadata for live Streamlit waterfall/table
    shap_artifacts = {
        "expected_value": expected_val,
        "bg_mean_t": bg_mean_t,
        "coef": coef,
        "orig_cols": orig_cols,
        "group_indices": group_indices,
        "trans_names": trans_names,
    }
    joblib.dump(shap_artifacts, MODELS_DIR / "shap_explainer_artifacts.joblib")
    return shap_global_df


# ---------------------------------------------------------------------------
# Phase 7: Split Conformal Prediction Intervals
# ---------------------------------------------------------------------------
def run_phase7_conformal(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Calibrate split conformal prediction intervals on a dedicated calibration fold."""
    X_prop, X_cal, y_prop, y_cal = train_test_split(
        X_train, y_train, test_size=0.25, random_state=RANDOM_STATE
    )
    pre_prop, _, _ = build_preprocessor(X_prop)
    est_clone = best_pipeline.named_steps["model"].__class__(**best_pipeline.named_steps["model"].get_params())
    cal_pipe = Pipeline([("preprocessor", pre_prop), ("model", est_clone)])
    cal_pipe.fit(X_prop, y_prop)

    cal_residuals = np.abs(y_cal.values - cal_pipe.predict(X_cal))
    n_cal = len(cal_residuals)
    y_test_pred = best_pipeline.predict(X_test)
    test_abs_err = np.abs(y_test.values - y_test_pred)

    rows = []
    meta: dict[str, Any] = {"n_calibration": int(n_cal), "n_test": int(len(y_test))}
    for alpha, label in [(0.20, "80%"), (0.10, "90%"), (0.05, "95%")]:
        level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(cal_residuals, level, method="higher"))
        emp_cov = float(np.mean(test_abs_err <= q_hat) * 100.0)
        rows.append(
            {
                "Target Coverage": label,
                "Alpha": alpha,
                "Conformal Half-Width q (₹)": round(q_hat, 2),
                "Full Interval Width 2q (₹)": round(2.0 * q_hat, 2),
                "Empirical Test Coverage (%)": round(emp_cov, 2),
            }
        )
        meta[f"q_{label.replace('%', '')}"] = round(q_hat, 2)
        meta[f"emp_coverage_{label.replace('%', '')}"] = round(emp_cov, 2)

    conf_df = pd.DataFrame(rows)
    conf_df.to_csv(REPORTS_DIR / "conformal_intervals.csv", index=False)
    (MODELS_DIR / "conformal_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Plot 90% prediction intervals on a sorted sample of 60 test records
    q90 = meta["q_90"]
    sample_idx = np.linspace(0, len(y_test) - 1, 55, dtype=int)
    order = np.argsort(y_test_pred[sample_idx])
    idx_sorted = sample_idx[order]
    yt_s = y_test.values[idx_sorted]
    yp_s = y_test_pred[idx_sorted]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x_pos = np.arange(len(idx_sorted))
    ax.fill_between(x_pos, yp_s - q90, yp_s + q90, color="#99F6E4", alpha=0.55, label=f"90% Conformal Interval (±₹{q90:,.0f})")
    ax.plot(x_pos, yp_s, color="#0F766E", linewidth=1.8, label="Predicted Premium")
    ax.scatter(x_pos, yt_s, color="#0F172A", s=18, zorder=5, label="Actual Test Premium")
    ax.set_title(f"Split Conformal 90% Prediction Intervals (Empirical Test Coverage: {meta['emp_coverage_90']:.1f}%)", fontweight="bold")
    ax.set_xlabel("Sampled Test Individuals (Sorted by Predicted Premium)")
    ax.set_ylabel("Annual Premium (₹)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "conformal_intervals.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return conf_df


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare_data()
    print("Loaded dataset:", df.shape)

    eda_summary = run_phase1_eda(df)
    print("Phase 1 EDA complete. Outliers (IQR):", eda_summary["target_stats"]["iqr_outlier_count"])

    X = df.drop(columns=["annual_premium"]).copy()
    y = df["annual_premium"].copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    preprocessor, _, _ = build_preprocessor(X_train)

    vif_df = compute_vif_table(X_train)
    print("\nPhase 2 VIF Multicollinearity:\n", vif_df.to_string(index=False))

    feat_df = run_phase2_feature_experiments(X_train, y_train, cv)
    print("\nPhase 2 Feature Experiments:\n", feat_df.to_string(index=False))

    cv_df = run_phase3_model_comparison(X_train, y_train, preprocessor, cv)
    print("\nPhase 3 7-Model 5-Fold CV:\n", cv_df.round(3).to_string(index=False))

    tuning_df, best_pipeline, winning_name = run_phase4_tuning(X_train, y_train, preprocessor, cv)
    print("\nPhase 4 GridSearchCV Tuning:\n", tuning_df.to_string(index=False))
    print("Winning tuned model:", winning_name)

    # Save winning tuned pipeline (compatible with 14-column schema)
    joblib.dump(best_pipeline, MODELS_DIR / "best_health_insurance_model.joblib")

    test_metrics, age_err, cov_err = run_phase5_evaluation(best_pipeline, X_test, y_test, winning_name)
    print("\nPhase 5 Untouched Test Metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in test_metrics.items()})

    shap_df = run_phase6_shap(best_pipeline, X_train, X_test)
    print("\nPhase 6 Top 5 SHAP Features:\n", shap_df.head(5).to_string(index=False))

    conf_df = run_phase7_conformal(best_pipeline, X_train, y_train, X_test, y_test)
    print("\nPhase 7 Split Conformal Intervals:\n", conf_df.to_string(index=False))


if __name__ == "__main__":
    main()
