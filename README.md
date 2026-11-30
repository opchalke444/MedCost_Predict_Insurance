# MedCostPredict — Indian Individual Health Insurance Premium Prediction

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56.0-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-0D9488)
![Status](https://img.shields.io/badge/Status-Educational%20Demo-0D9488)

An end-to-end machine-learning project and interactive **Streamlit** web application that estimates an individual's **annual health-insurance premium** in Indian Rupees (INR, ₹) from demographic, health, lifestyle, and coverage inputs.

> [!IMPORTANT]
> **Synthetic Data Disclaimer:** This project is trained on a **5,000-row synthetic dataset** generated from illustrative assumptions. It is **not** an actual Indian insurer pricing engine, underwriting system, or guaranteed quotation. All predictions are illustrative educational estimates only.

---

## 1. Problem Statement & Objective

The objective of **MedCostPredict** is to deliver a reproducible regression workflow and clean web interface that:
1. Cleans, validates, and explores a 5,000-row synthetic Indian individual health-insurance dataset in Google Colab / Jupyter.
2. Compares four regression models using **5-fold cross-validation** on the training split without test-set leakage.
3. Selects the best pipeline by **lowest mean CV MAE**, evaluates it once on an untouched 20% test set, and exports the complete preprocessing + estimator pipeline with `joblib`.
4. Serves the trained pipeline in **MedCostPredict**, computing BMI automatically and presenting an estimated annual premium in INR without requiring login or storing user inputs.

---

## 2. Synthetic Dataset Overview

- **File:** `data/indian_individual_health_insurance_synthetic_5000_updated.csv`
- **Size:** `5,000` rows × `15` columns (`0` missing values, `0` duplicate rows)
- **Target (`annual_premium`):** Range `₹4,190.00` – `₹22,520.00` (mean `₹11,338.86`, median `₹11,110.00`, std `₹3,124.54`)

---

## 3. Input Features & Target

### Input Features (`14` columns)

| Feature | Type / Categories | Observed Dataset Values / Range |
| :--- | :--- | :--- |
| `age` | Integer (years) | `18` – `75` (mean `46.48`) |
| `gender` | Categorical | `Male`, `Female`, `Other` |
| `height_cm` | Float (cm) | `140.0` – `195.0` |
| `weight_kg` | Float (kg) | `35.0` – `119.4` |
| `bmi` | Float (kg/m², auto-calculated) | `9.4` – `47.8` |
| `diabetes` | Categorical | `No`, `Yes` |
| `blood_pressure` | Categorical | `No`, `Yes` |
| `heart_disease` | Categorical | `No`, `Yes` |
| `asthma` | Categorical | `No`, `Yes` |
| `smoking` | Categorical | `No`, `Yes` |
| `alcohol_consumption` | Categorical | `No`, `Yes` |
| `previous_surgeries` | Integer | `0`, `1`, `2`, `3` |
| `sum_insured` | Integer (INR coverage) | `300000`, `500000`, `1000000`, `1500000`, `2000000` |
| `policy_term` | Integer (years) | `2`, `3`, `5`, `10` |

### Target Variable
- **`annual_premium`** (`float64`, INR/year): Estimated **yearly** premium, not the cumulative outlay across the policy term. `sum_insured` represents the maximum coverage cap, not the premium.

---

## 4. Automatic BMI Calculation

Users never enter BMI manually. Both the notebook prediction helper and **MedCostPredict** compute BMI directly from height and weight:

$$
\text{BMI} = \frac{\text{Weight (kg)}}{\left(\text{Height (cm)} / 100\right)^2}
$$

(`bmi = weight_kg / (height_cm / 100) ** 2`)

---

## 5. Models & Preprocessing Pipeline

All four models share an identical `ColumnTransformer` preprocessing pipeline to prevent data leakage:
- **Numerical (`age`, `height_cm`, `weight_kg`, `bmi`, `previous_surgeries`, `sum_insured`, `policy_term`):** `SimpleImputer(strategy="median")` + `StandardScaler()`
- **Categorical (`gender`, `diabetes`, `blood_pressure`, `heart_disease`, `asthma`, `smoking`, `alcohol_consumption`):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

Compared regressors:
1. **Ridge Regression** (`alpha=1.0`)
2. **Gradient Boosting Regressor** (`n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `random_state=42`)
3. **Random Forest Regressor** (`n_estimators=300`, `random_state=42`)
4. **K-Nearest Neighbors (KNN) Regressor** (`n_neighbors=7`, `weights="distance"`)

---

## 6. Evaluation Methodology & Metrics

1. **80/20 Train/Test Split (`random_state=42`):** `4,000` training rows for cross-validation; `1,000` rows held out untouched for final evaluation.
2. **5-Fold Cross-Validation (`KFold(n_splits=5, shuffle=True, random_state=42)`):** Preprocessing fits inside each fold. Lowest mean CV **MAE** selects the final model.
3. **Metric Definitions:**
   - **MAE:** Mean absolute error in INR ($\frac{1}{n}\sum |y_i - \hat{y}_i|$)
   - **MSE:** Mean squared error in $\text{INR}^2$ ($\frac{1}{n}\sum (y_i - \hat{y}_i)^2$)
   - **RMSE:** Root mean squared error in INR ($\sqrt{\text{MSE}}$)
   - **R²:** Proportion of variance in `annual_premium` explained by the model

---

## 7. Actual Notebook Results

### 5-Fold Cross-Validation (`reports/model_comparison.csv`)

| Model | Mean CV MAE (₹) | Mean CV MSE | Mean CV RMSE (₹) | Mean CV R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** *(Selected)* | **467.07** | **342,968.69** | **585.42** | **0.9643** |
| Gradient Boosting | 536.69 | 463,001.27 | 680.19 | 0.9519 |
| Random Forest | 620.76 | 632,416.10 | 795.01 | 0.9343 |
| KNN Regressor | 930.44 | 1,499,642.67 | 1,224.31 | 0.8444 |

### Untouched 20% Test Set (`reports/test_metrics.csv`)

| Metric | Score |
| :--- | :---: |
| **Test MAE** | `₹484.23` (`484.2322`) |
| **Test MSE** | `361,780.99` (`361780.9875`) |
| **Test RMSE** | `₹601.48` (`601.4823`) |
| **Test R²** | `0.9646` |

### Top Features by Permutation Importance (`reports/permutation_importance.csv`)
1. `sum_insured` (`1,855.12 ± 47.28`)
2. `age` (`1,468.40 ± 28.15`)
3. `bmi` (`1,097.66 ± 37.68`)
4. `weight_kg` (`523.81 ± 9.72`)
5. `diabetes` (`250.17 ± 5.74`)

### Diagnostic Visuals

![5-Fold Cross-Validation Model Comparison](assets/model_cv_comparison.png)

![Actual vs Predicted and Residual Distribution](assets/actual_vs_predicted_and_residuals.png)

![Permutation Feature Importance](assets/permutation_importance.png)

---

## 8. Quick Start (Run Locally)

### Installation
```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Launch Streamlit App
```powershell
streamlit run app/app.py
```
Open the local URL shown in your terminal (typically `http://localhost:8501`).

### Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```
GitHub Actions CI (`.github/workflows/ci.yml`) runs this unit and headless Streamlit `AppTest` suite automatically on every push and pull request to `main`.

---

## 9. Project Structure

```text
MedCost_Predict_Insurance/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── app/
│   └── app.py
├── assets/
│   ├── actual_vs_predicted_and_residuals.png
│   ├── medcost_logo.png
│   ├── model_cv_comparison.png
│   └── permutation_importance.png
├── data/
│   └── indian_individual_health_insurance_synthetic_5000_updated.csv
├── models/
│   └── best_health_insurance_model.joblib
├── notebooks/
│   └── Indian_Health_Insurance_Premium_Prediction_Colab.ipynb
├── reports/
│   ├── model_comparison.csv
│   ├── permutation_importance.csv
│   └── test_metrics.csv
├── tests/
│   └── test_app.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 10. Limitations & Responsible Use

- **Synthetic Data Only:** Relationships and term variations reflect synthetic data generation assumptions, not verified Indian insurance underwriting rules or IRDAI tariffs.
- **No Coverage Guarantee:** Policy terms (`2`, `3`, `5`, or `10` years) do not guarantee lifetime coverage or renewal terms.
- **Zero Data Storage:** The Streamlit app does not require authentication and does not save, log, or transmit user health inputs.
- **Version Compatibility:** Keep `scikit-learn==1.8.0`, `joblib==1.5.3`, `pandas`, and `numpy` aligned with the training environment.

---

## 11. License

Released under the [MIT License](LICENSE).
