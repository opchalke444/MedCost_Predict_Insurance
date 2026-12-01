# MedCostPredict — Indian Individual Health Insurance Premium Prediction

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP%200.54.1-0D9488)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56.0-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-0D9488)

An applied Machine Learning project and 5-tab **Streamlit** demonstration (`MedCostPredict`) that estimates an individual's **annual health-insurance premium** in Indian Rupees (INR, ₹), explains predictions using **SHAP**, quantifies uncertainty via **Split Conformal Prediction Intervals**, and evaluates **7 regression algorithms** with leak-free cross-validation and `GridSearchCV` hyperparameter tuning.

> [!IMPORTANT]
> **Synthetic Data Disclaimer:** This project is trained on a **5,000-row synthetic dataset** generated from illustrative assumptions. It is **not** an actual Indian insurer pricing engine, underwriting system, or guaranteed quotation. Neither point estimates nor conformal intervals guarantee market insurance premiums.

---

## 1. End-to-End 8-Phase ML Architecture

| Phase | Scope | Key Script / Artifacts |
| :---: | :--- | :--- |
| **1** | Exploratory Data Analysis & IQR Outlier Detection | `src/ml_pipeline.py` · `reports/eda_summary.json` · `assets/eda_overview.png` |
| **2** | Feature Engineering, VIF Multicollinearity & CV Ablation | `reports/vif_multicollinearity.csv` · `reports/feature_experiments.csv` · `assets/feature_ablation.png` |
| **3** | 7-Model 5-Fold Cross-Validation Comparison | `reports/model_comparison.csv` · `assets/model_cv_comparison.png` |
| **4** | `GridSearchCV` Hyperparameter Tuning (Train Split Only) | `reports/tuning_results.csv` · `reports/ridge_alpha_curve.csv` · `assets/ridge_alpha_tuning.png` |
| **5** | Untouched Test Metrics (`MAE`, `MedAE`, `RMSE`, `MAPE`, `R²`) & Subgroups | `reports/test_metrics.csv` · `reports/subgroup_errors_*.csv` · `assets/subgroup_error_analysis.png` |
| **6** | Explainable AI (Global & Local SHAP + Waterfall) | `reports/shap_global_importance.csv` · `assets/shap_summary.png` · `assets/shap_waterfall_example.png` |
| **7** | Split Conformal Prediction Intervals (80% / 90% / 95%) | `reports/conformal_intervals.csv` · `models/conformal_metadata.json` · `assets/conformal_intervals.png` |
| **8** | Research Limitations, Viva Notes & 5-Tab Streamlit UI | `docs/VIVA_AND_RESEARCH_NOTES.md` · `app/app.py` |

*(The original Colab notebook `notebooks/Indian_Health_Insurance_Premium_Prediction_Colab.ipynb` and original dataset `data/indian_individual_health_insurance_synthetic_5000_updated.csv` remain preserved and unmodified.)*

---

## 2. Dataset, Features & Automatic BMI

- **Shape:** `5,000` rows × `15` columns (`0` missing values, `0` duplicate rows)
- **Target (`annual_premium`):** `₹4,190.00` – `₹22,520.00` (mean `₹11,338.86`, median `₹11,110.00`, skewness `0.3959`, `31` IQR upper outliers above `₹19,933.75`)
- **14 Input Features:** `age` (18–75), `gender` (`Male`/`Female`/`Other`), `height_cm` (140–195), `weight_kg` (35–119.4), `bmi` (auto-calculated), `diabetes`, `blood_pressure`, `heart_disease`, `asthma`, `smoking`, `alcohol_consumption` (`No`/`Yes`), `previous_surgeries` (0–3), `sum_insured` (`₹3L`–`₹20L`), `policy_term` (`2`, `3`, `5`, `10` years).

$$
\text{BMI} = \frac{\text{Weight (kg)}}{\left(\text{Height (cm)} / 100\right)^2}
$$

(`bmi = weight_kg / (height_cm / 100) ** 2`)

![Exploratory Data Analysis Overview](assets/eda_overview.png)

---

## 3. Multicollinearity (VIF) & Feature Ablation

Because BMI is algebraically derived from height and weight, numeric multicollinearity is high (`bmi` VIF = `90.23`, `weight_kg` VIF = `73.88`, `height_cm` VIF = `18.75`, while `age`, `previous_surgeries`, `sum_insured`, and `policy_term` all have VIF = `1.00`). Five-fold CV ablation with Ridge Regression (`alpha=1.0`) showed keeping all 14 features yields the lowest CV MAE:

| Feature Set | Features | 5-Fold CV MAE (₹) | CV RMSE (₹) | CV R² |
| :--- | :---: | :---: | :---: | :---: |
| **All 14 Features (Height + Weight + BMI)** | **14** | **467.07** | **585.42** | **0.96435** |
| Engineered (`+ Age×BMI + Risk Count`) | 16 | 467.39 | 585.78 | 0.96430 |
| BMI Only (Drop Height & Weight) | 12 | 473.66 | 594.87 | 0.96318 |
| Height + Weight Only (Drop BMI) | 13 | 480.46 | 603.77 | 0.96206 |
| Pruned Weak Features (Drop Gender & Asthma) | 12 | 487.33 | 612.30 | 0.96097 |

![Feature Ablation Comparison](assets/feature_ablation.png)

---

## 4. 7-Model Comparison & `GridSearchCV` Tuning

All models share an identical leak-free `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder` for categorical) fitted inside each 5-fold CV fold on the `4,000`-row training split:

| Model | Mean CV MAE (₹) | Mean CV RMSE (₹) | Mean CV R² |
| :--- | :---: | :---: | :---: |
| **Ridge Regression (`α=1.0`)** *(Selected)* | **467.07** | **585.42** | **0.964** |
| Linear Regression | 467.10 | 585.38 | 0.964 |
| Lasso Regression (`α=1.0`) | 467.47 | 585.84 | 0.964 |
| Gradient Boosting (default) | 536.69 | 680.19 | 0.952 |
| Random Forest | 620.76 | 795.01 | 0.934 |
| KNN Regressor | 930.44 | 1,224.31 | 0.844 |
| Dummy Regressor (mean baseline) | 2,499.74 | 3,106.08 | -0.001 |

**`GridSearchCV` Tuned Results (`reports/tuning_results.csv`):**
- **Ridge Regression** (`alpha=1.0` from `{0.001, 0.01, 0.1, 1.0, 10.0, 100.0}`): Tuned CV MAE **`₹467.07`**
- **Lasso Regression** (`alpha=0.1`): Tuned CV MAE `₹467.09`
- **Gradient Boosting** (`learning_rate=0.1, max_depth=2, n_estimators=250`): Tuned CV MAE improved from `₹536.69` → **`₹473.05`**
- **Random Forest** (`max_depth=16, min_samples_split=2, n_estimators=300`): Tuned CV MAE `₹619.71`

![5-Fold CV 7-Model Comparison](assets/model_cv_comparison.png)

![Ridge Alpha Tuning Curve](assets/ridge_alpha_tuning.png)

---

## 5. Untouched Test Set, Explainability (SHAP) & Conformal Intervals

Evaluated **once** on the untouched `1,000`-row test set:
- **MAE:** `₹484.23` · **Median AE:** `₹420.99` · **RMSE:** `₹601.48` · **MAPE:** `4.66%` · **R²:** `0.9646`

### Split Conformal Prediction Intervals (`reports/conformal_intervals.csv`)

| Target Coverage | Half-Width `q` (₹) | Full Width `2q` (₹) | Empirical Test Coverage |
| :---: | :---: | :---: | :---: |
| `80%` | `₹732.01` | `₹1,464.01` | `78.3%` |
| **`90%`** | **`₹961.98`** | **`₹1,923.96`** | **`89.4%`** |
| `95%` | `₹1,131.21` | `₹2,262.41` | `94.5%` |

![SHAP Summary Plot](assets/shap_summary.png)

![SHAP Waterfall Example](assets/shap_waterfall_example.png)

![Split Conformal Prediction Intervals](assets/conformal_intervals.png)

![Actual vs Predicted and Residual Distribution](assets/actual_vs_predicted_and_residuals.png)

![Subgroup Error Analysis](assets/subgroup_error_analysis.png)

---

## 6. Quick Start, ML Pipeline & Tests

```powershell
# 1. Create and activate virtual environment
py -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Re-run the full 8-phase ML experimentation pipeline
python -u src/ml_pipeline.py

# 4. Run unit and headless Streamlit UI tests
python -m unittest discover -s tests -v

# 5. Launch the 5-tab Streamlit application
streamlit run app/app.py
```

---

## 7. Project Structure

```text
MedCost_Predict_Insurance/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── app/
│   └── app.py
├── assets/
│   ├── actual_vs_predicted_and_residuals.png
│   ├── conformal_intervals.png
│   ├── eda_overview.png
│   ├── feature_ablation.png
│   ├── medcost_logo.png
│   ├── model_cv_comparison.png
│   ├── permutation_importance.png
│   ├── ridge_alpha_tuning.png
│   ├── shap_summary.png
│   ├── shap_waterfall_example.png
│   └── subgroup_error_analysis.png
├── data/
│   └── indian_individual_health_insurance_synthetic_5000_updated.csv
├── docs/
│   └── VIVA_AND_RESEARCH_NOTES.md
├── models/
│   ├── best_health_insurance_model.joblib
│   ├── conformal_metadata.json
│   └── shap_explainer_artifacts.joblib
├── notebooks/
│   └── Indian_Health_Insurance_Premium_Prediction_Colab.ipynb
├── reports/
│   ├── conformal_intervals.csv
│   ├── eda_summary.json
│   ├── feature_experiments.csv
│   ├── model_comparison.csv
│   ├── permutation_importance.csv
│   ├── ridge_alpha_curve.csv
│   ├── shap_global_importance.csv
│   ├── subgroup_errors_age.csv
│   ├── subgroup_errors_coverage.csv
│   ├── test_metrics.csv
│   ├── tuning_results.csv
│   └── vif_multicollinearity.csv
├── src/
│   └── ml_pipeline.py
├── tests/
│   └── test_app.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 8. Documentation & License

- Viva Q&A and research limitations: [docs/VIVA_AND_RESEARCH_NOTES.md](docs/VIVA_AND_RESEARCH_NOTES.md)
- Released under the [MIT License](LICENSE).
