# MedCostPredict — ML Theory, Research Notes & Viva Preparation Guide

## 1. Synthetic Dataset Methodology & Limitations (Phase 8)

### Dataset Construction & Characteristics
- **Source File:** `data/indian_individual_health_insurance_synthetic_5000_updated.csv`
- **Size:** 5,000 rows × 15 columns (14 input features + 1 continuous target `annual_premium`), 0 missing values, 0 duplicates.
- **Why Suitable for Regression Demonstration:** It combines numeric physiological variables (`age`, `height_cm`, `weight_kg`, `bmi`), count/ordinal variables (`previous_surgeries`, `policy_term`, `sum_insured`), and binary/categorical risk indicators (`gender`, `diabetes`, `blood_pressure`, `heart_disease`, `asthma`, `smoking`, `alcohol_consumption`), allowing clean demonstration of preprocessing pipelines, multicollinearity, regularization, ensemble methods, SHAP explainability, and conformal uncertainty intervals.

### Key Limitations Compared to Real-World Indian Insurer Pricing
1. **Illustrative Synthetic Relationships:** Real health insurance premiums in India depend on age bands, city/zone tiers, family-floater vs. individual structures, waiting periods, co-pay clauses, room-rent sub-limits, claim-free bonuses, GST, and IRDAI-filed actuarial tables. None of these real tariff structures are represented here.
2. **No Generalization Guarantee to Market Quotes:** High `R²` on a held-out synthetic split measures fidelity to the synthetic generator's patterns—it does **not** validate real-world actuarial accuracy.
3. **Feature & Range Coverage:** Represented ranges are bounded (`age` 18–75, `height_cm` 140–195 cm, `weight_kg` 35–119.4 kg, `previous_surgeries` 0–3, `sum_insured` ₹3L–₹20L, `policy_term` 2/3/5/10 years). Predictions outside these ranges extrapolate beyond training support.
4. **Potential Biases:** Synthetic prevalence of chronic conditions or smoking/alcohol may not match Indian epidemiological distributions across regions or income brackets.

---

## 2. Core Viva Questions & Answers

### 1. Regression — *Why is this a regression problem?*
Because the target variable (`annual_premium`) is a **continuous numeric quantity** in Indian Rupees (`₹4,190` to `₹22,520`), rather than discrete class labels. We predict a real-valued amount and evaluate error magnitude using continuous regression losses (`MAE`, `RMSE`, `MedAE`, `MAPE`, `R²`).

### 2. Preprocessing — *Why do we scale numerical features?*
Features have vastly different numeric scales (`sum_insured` reaches `2,000,000` while `previous_surgeries` is `0–3` and `policy_term` is `2–10`).
- **Ridge / Lasso:** L2 and L1 penalties depend directly on coefficient magnitudes; without `StandardScaler`, large-scale features would have tiny coefficients and receive unfairly tiny regularization penalties.
- **KNN:** Euclidean distance is dominated by whichever feature has the largest raw scale unless all features are standardized to zero mean and unit variance.
- **Leakage Prevention:** `StandardScaler` is fitted **inside** each training/CV fold via `Pipeline`, never on the full dataset before splitting.

### 3. Encoding — *Why do categorical variables need encoding?*
Scikit-learn estimators operate on numerical matrices. `OneHotEncoder(handle_unknown="ignore")` converts categories (`Male`/`Female`/`Other`, `No`/`Yes`) into binary indicator columns without imposing an artificial numerical order (unlike ordinal integer encoding).

### 4. Multicollinearity — *How do Height, Weight, and BMI interact?*
Because $\text{BMI} = \frac{\text{weight\_kg}}{(\text{height\_cm}/100)^2}$, `weight_kg`, `height_cm`, and `bmi` share overlapping information (measured via **Variance Inflation Factor, VIF**).
- High VIF inflates the variance of unregularized OLS linear regression coefficients, making individual weights unstable.
- Feature-ablation experiments (`reports/feature_experiments.csv`) test `All 14 features` vs `BMI only` vs `Height + Weight only` vs `Pruned weak features` via 5-fold CV instead of guessing blindly.

### 5. Ridge Regression (L2) — *What does L2 regularization do?*
Ridge minimizes:
$$\min_{\beta} \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \beta_j^2$$
It shrinks correlated coefficients smoothly toward zero (stabilizing them under multicollinearity like `height_cm`/`weight_kg`/`bmi`) without dropping features entirely. Larger $\alpha$ increases bias and reduces variance.

### 6. Lasso Regression (L1) — *How does L1 regularization differ from L2?*
Lasso replaces $\beta_j^2$ with $|\beta_j|$:
$$\min_{\beta} \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |\beta_j|$$
Because the L1 penalty has sharp corners at zero, Lasso can shrink weak feature coefficients to **exactly zero**, performing embedded feature selection, whereas Ridge keeps all features with smaller weights.

### 7. Random Forest — *How does ensemble learning work?*
Random Forest trains many deep decision trees independently in parallel on **bootstrap samples** (bagging) and random feature subsets at each split, then averages their predictions to reduce variance and overfitting.

### 8. Gradient Boosting — *How are successive models trained?*
Gradient Boosting builds trees **sequentially**: each new shallow tree (`max_depth=3`) is fitted to the **negative gradient (pseudo-residuals)** of the previous ensemble's errors, scaled by `learning_rate` to correct mistakes gradually.

### 9. Cross-Validation — *Why use 5-fold validation?*
A single validation split can be lucky or unlucky. 5-fold CV partitions the 80% training split into 5 folds, trains on 4 and validates on 1 in rotation, and averages metrics across all 5 folds—giving a more reliable generalization estimate while keeping the 20% test set completely untouched.

### 10. Hyperparameter Tuning — *Why tune `alpha` and tree depth, and why not use the test set?*
Hyperparameters (`alpha` in Ridge/Lasso, `max_depth`/`n_estimators`/`min_samples_split` in trees) are set *before* training and control model complexity / bias-variance trade-off. Using `GridSearchCV` inside the training folds prevents **data leakage**—repeatedly picking hyperparameters on `X_test` would overfit the test set and yield overly optimistic error estimates.

### 11. Evaluation Metrics — *Difference between MAE, MedAE, RMSE, MAPE, and R²*
- **MAE ($\frac{1}{n}\sum|y_i-\hat{y}_i|$):** Average absolute rupee error; easy to explain and less sensitive to outliers.
- **MedAE ($\text{median}(|y_i-\hat{y}_i|)$):** Typical error unaffected by extreme tail predictions.
- **RMSE ($\sqrt{\frac{1}{n}\sum(y_i-\hat{y}_i)^2}$):** Squaring residuals penalizes large errors much more heavily than MAE; always $\text{RMSE} \ge \text{MAE}$.
- **MAPE:** Mean percentage error relative to actual premium (guarded against division by zero).
- **$R^2 = 1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$:** Fraction of target variance explained by the model compared to predicting the mean (`DummyRegressor`).

### 12. SHAP Explainability — *How do we explain an individual prediction?*
SHAP (SHapley Additive exPlanations) decomposes a single prediction additively:
$$f(x) = E[f(X)] + \sum_{i=1}^{n} \phi_i$$
- $E[f(X)]$: expected baseline prediction over the training background.
- $\phi_i$: exact Shapley contribution of feature $i$ pushing the prediction higher (positive) or lower (negative) than the baseline.
- **Crucial caveat:** SHAP explains **how the trained model behaves**, not real-world medical or actuarial causation.

### 13. Conformal Prediction — *How do we estimate prediction uncertainty?*
Split Conformal Prediction holds out a separate calibration set (`1,000` rows from the training split), computes absolute calibration residuals $|y_i - \hat{y}_i|$, takes the $(1-\alpha)$ quantile $q$, and constructs distribution-free prediction intervals:
$$[\hat{y} - q, \ \hat{y} + q]$$
We then check empirical coverage on the untouched test set (`X_test`) to verify it achieves near the target coverage (e.g., 90%). Like the point prediction, this reflects uncertainty in the synthetic model—not a guaranteed real-world quote.
