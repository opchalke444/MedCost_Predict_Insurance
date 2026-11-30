# MedCostPredict — Indian Individual Health Insurance Premium Prediction

An end-to-end educational machine-learning project and no-login Streamlit web application that estimates an individual's **annual health-insurance premium** in Indian Rupees (INR, ₹) from demographic, health, lifestyle, and coverage inputs.

> **Important Disclosure:** This project is trained on a **synthetic 5,000-row dataset** generated from illustrative assumptions. It is **not** an actual Indian insurer pricing engine, underwriting system, or guaranteed quotation. All predictions are illustrative educational estimates only.

---

## 1. Problem Statement & Objective

The objective of this project is to build and deploy a reproducible regression workflow and interactive web application that:
1. Cleans, explores, and validates a 5,000-row synthetic Indian individual health-insurance dataset in a Google Colab / Jupyter notebook.
2. Compares four regression algorithms using 5-fold cross-validation without test-set leakage.
3. Selects the best model by lowest mean cross-validation MAE, evaluates it once on an untouched 20% test set, and exports the complete preprocessing + estimator `scikit-learn` pipeline via `joblib`.
4. Serves the saved pipeline through **MedCostPredict**, a clean, no-login Streamlit interface that computes BMI automatically and displays estimated annual premiums in INR.

---

## 2. Synthetic Dataset Description

- **File:** `data/indian_individual_health_insurance_synthetic_5000_updated.csv` (copied unchanged from `medical_dataset.csv.csv`)
- **Shape:** `5,000` rows × `15` columns (`0` missing values, `0` duplicate rows)
- **Target (`annual_premium`):** Range `₹4,190.00` to `₹22,520.00` (mean `₹11,338.86`, median `₹11,110.00`, std `₹3,124.54`)

---

## 3. Input Features and Target

### Input Features (14 columns)

| Feature | Type / Categories | Observed Dataset Range / Values |
| :--- | :--- | :--- |
| `age` | Integer (years) | `18` to `75` (mean `46.48`) |
| `gender` | Categorical | `Male`, `Female`, `Other` |
| `height_cm` | Float (cm) | `140.0` to `195.0` |
| `weight_kg` | Float (kg) | `35.0` to `119.4` |
| `bmi` | Float (kg/m², auto-computed) | `9.4` to `47.8` |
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
- `annual_premium` (Float, INR per year) — represents the estimated **yearly** premium, not the cumulative total payable across the multi-year policy term. `sum_insured` is the coverage amount subject to policy terms, not the premium.

---

## 4. Automatic BMI Calculation

Neither the notebook prediction helper nor the Streamlit UI asks the user to type BMI manually. BMI is always computed directly from height and weight:

$$\text{BMI} = \frac{\text{weight\_kg}}{(\text{height\_cm} / 100)^2}$$

---

## 5. Models Compared

Four distinct regression models were wrapped inside an identical `scikit-learn` preprocessing `Pipeline`:
- **Numerical features (`age`, `height_cm`, `weight_kg`, `bmi`, `previous_surgeries`, `sum_insured`, `policy_term`):** `SimpleImputer(strategy="median")` + `StandardScaler()`
- **Categorical features (`gender`, `diabetes`, `blood_pressure`, `heart_disease`, `asthma`, `smoking`, `alcohol_consumption`):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

Compared estimators:
1. **Ridge Regression** (`alpha=1.0`)
2. **Gradient Boosting Regressor** (`n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `random_state=42`)
3. **Random Forest Regressor** (`n_estimators=300`, `random_state=42`)
4. **K-Nearest Neighbors (KNN) Regressor** (`n_neighbors=7`, `weights="distance"`)

---

## 6. Train/Test Split & 5-Fold Cross-Validation Methodology

1. **80/20 Split (`random_state=42`):** `4,000` rows for training/model selection and `1,000` rows reserved as an untouched test set.
2. **5-Fold Cross-Validation (`KFold(n_splits=5, shuffle=True, random_state=42)`):** Preprocessing is fitted inside each CV fold through the `Pipeline` to prevent data leakage.
3. **Selection Rule:** Lowest mean 5-fold CV **MAE** selects the winning model; RMSE and R² serve as supporting checks.
4. **Single Test Evaluation:** The selected pipeline is refitted once on all `4,000` training rows and evaluated once on the `1,000` held-out test rows.

---

## 7. Evaluation Metric Definitions

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual annual premiums in INR ($\frac{1}{n}\sum |y_i - \hat{y}_i|$). Easy to interpret directly in rupees.
- **MSE (Mean Squared Error):** Average of squared errors in $\text{INR}^2$ ($\frac{1}{n}\sum (y_i - \hat{y}_i)^2$).
- **RMSE (Root Mean Squared Error):** Square root of MSE ($\sqrt{\text{MSE}}$), reported in INR and penalizing larger errors more heavily than MAE.
- **R² (Coefficient of Determination):** Proportion of variance in `annual_premium` explained by the model.

---

## 8. Actual Notebook Results

### 5-Fold Cross-Validation Comparison (`reports/model_comparison.csv`)

| Model | Mean CV MAE (₹) | Mean CV MSE | Mean CV RMSE (₹) | Mean CV R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** | **467.07** | **342,968.69** | **585.42** | **0.9643** |
| Gradient Boosting | 536.69 | 463,001.27 | 680.19 | 0.9519 |
| Random Forest | 620.76 | 632,416.10 | 795.01 | 0.9343 |
| KNN Regressor | 930.44 | 1,499,642.67 | 1,224.31 | 0.8444 |

**Selected Model:** `Ridge Regression` (lowest mean CV MAE of `₹467.07`).

### Untouched 20% Test-Set Metrics (`reports/test_metrics.csv`)

| Metric | Value |
| :--- | :---: |
| **Test MAE** | `₹484.23` (`484.2322`) |
| **Test MSE** | `361,780.99` (`361780.9875`) |
| **Test RMSE** | `₹601.48` (`601.4823`) |
| **Test R²** | `0.9646` |

### Top Drivers by Permutation Importance (`reports/permutation_importance.csv`)
Top 5 features by mean decrease in negative MAE on the test set (10 repeats):
1. `sum_insured` (`1,855.12 ± 47.28`)
2. `age` (`1,468.40 ± 28.15`)
3. `bmi` (`1,097.66 ± 37.68`)
4. `weight_kg` (`523.81 ± 9.72`)
5. `diabetes` (`250.17 ± 5.74`)

---

## 9. Installation Instructions

Ensure **Python 3** (tested with Python `3.14.2` and `scikit-learn==1.8.0`) is installed.

1. Open a terminal in the project root directory.
2. Create and activate a virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     py -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Upgrade `pip` and install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 10. How to Run Streamlit Locally

Make sure `models/best_health_insurance_model.joblib` exists (generated by running `notebooks/Indian_Health_Insurance_Premium_Prediction_Colab.ipynb`), then run from the project root:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`). Stop the server anytime with `Ctrl+C`.

---

## 11. Project Folder Structure

```text
Medical_insurance_cost_prediction/
|-- app/
|   `-- app.py
|-- assets/
|-- data/
|   `-- indian_individual_health_insurance_synthetic_5000_updated.csv
|-- models/
|   `-- best_health_insurance_model.joblib
|-- notebooks/
|   `-- Indian_Health_Insurance_Premium_Prediction_Colab.ipynb
|-- reports/
|   |-- model_comparison.csv
|   |-- permutation_importance.csv
|   `-- test_metrics.csv
|-- .gitignore
|-- README.md
`-- requirements.txt
```
*(Original source files `medical_dataset.csv.csv` and `Indian_Health_Insurance_Premium_Prediction_Colab.ipynb` in the root remain untouched as backups.)*

---

## 12. Screenshots

Optional screenshots of the running **MedCostPredict** desktop and mobile views can be placed in `assets/` and linked here after capturing locally.

---

## 13. Limitations & Responsible-Use Statement

- **Synthetic Data Only:** All relationships, including age scaling, condition loadings, and term variations, reflect synthetic generator assumptions rather than real-world actuarial pricing or IRDAI-approved Indian insurance tariffs.
- **No Eligibility or Coverage Guarantee:** Choosing a 2, 3, 5, or 10-year policy term in the demo does not represent a binding contract or lifetime renewal guarantee.
- **Privacy & No Data Storage:** The Streamlit app has no login, database, or logging of health or lifestyle answers. Do not collect or submit real users' medical records into this student demonstration.
- **Library Compatibility:** Keep `scikit-learn` (`1.8.0`), `joblib` (`1.5.3`), `pandas`, and `numpy` versions aligned between model training and Streamlit serving.
#   M e d C o s t P r e d i c t i o n  
 