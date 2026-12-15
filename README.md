# Auto Insurance Claim Risk Prediction & Imbalanced Classification Suite

An end-to-end supervised machine learning pipeline built on **58,592 motor insurance policy records** (`41` policy, customer, geographic, and vehicle engineering attributes) to predict binary claim propensity (`claim_status`) under severe class imbalance (**93.6% non-claim vs. 6.4% claim**). The workflow encompasses exploratory data analysis, stratified train-test splitting, high-dimensional categorical encoding (`39` raw features expanded to **`124` engineered features**), comparative benchmarking across **Logistic Regression, Decision Tree, and Random Forest** classifiers, `GridSearchCV` hyperparameter optimization, feature importance diagnostics, and serialized inference artifacts (`joblib`).

---

## Resume & Portfolio Impact Summary

* **Imbalanced Classification & Risk Modeling:** Engineered a supervised binary classification pipeline across **58,592 auto insurance policies** (`41` attributes, zero missing values) to identify high-risk claim policies (`6.4%` positive class / `14.6:1` imbalance ratio) using class-weighted loss optimization (`class_weight='balanced'`).
* **Feature Engineering & Leak-Free Preprocessing:** Removed non-predictive policy identifiers (`policy_id`), executed a stratified `80/20` split (`46,873` training / `11,719` test records), and built a `OneHotEncoder` + `StandardScaler` preprocessing pipeline transforming **12 numerical and 27 categorical variables into 124 model-ready features**.
* **Multi-Model Benchmarking & Hyperparameter Tuning:** Evaluated **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers across Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices—demonstrating why a `GridSearchCV`-tuned **Decision Tree (`max_depth=8`, `min_samples_split=5`)** achieves **69.47% Claim Recall** (`521` of `750` test claims captured) vs. `2.13%` Recall for uncalibrated Random Forest (`92.81%` accuracy paradox).
* **Actuarial Feature Importance & Production Serialization:** Quantified primary claim risk drivers—revealing that **`subscription_length` (33.44%)** and **`vehicle_age` (30.46%)** drive **63.90%** of predictive split importance—and exported reusable `.pkl` model and encoder artifacts (`joblib`) for single-policy claim probability scoring.

---

## Business Problem & Imbalanced Data Challenge

In property and casualty (P&C) insurance underwriting, claim events represent a small minority of active policies (**3,748 claims out of 58,592 policies**, or **6.40%**). Standard classifiers optimized purely for overall accuracy default to predicting the majority non-claim class (`0`), yielding deceptively high accuracy (`>92%`) while missing nearly all actual claims.

**Engineering Solution:**
1. **Stratified Sampling:** Preserved the exact `6.40%` positive claim rate across training (`46,873` rows) and holdout test (`11,719` rows) partitions (`stratify=y`, `random_state=42`).
2. **Cost-Sensitive Learning:** Applied `class_weight='balanced'` across all candidate estimators to penalize false negatives (missed claims) proportionally to inverse class frequencies.
3. **Recall & F1-Centric Selection:** Evaluated classifiers on **Claim Recall**, **F1-Score**, and **ROC-AUC** alongside confusion matrices rather than raw accuracy alone.

---

## Machine Learning Pipeline Architecture

    [Raw Dataset: Insurance claims data.csv (58,592 Policies x 41 Columns)]
                                    |
                                    v
    [1. Data Audit & Cleaning]
       -> Verified 0 null values across 58,592 records
       -> Dropped unique identifier (policy_id) -> 39 predictive features
                                    |
                                    v
    [2. Stratified Split & Feature Transformation]
       -> 80/20 Stratified Split: 46,873 Train | 11,719 Test (6.40% Claim Rate)
       -> OneHotEncoder (27 categorical -> 112 binary features) + 12 numerical = 124 features
       -> StandardScaler fit strictly on training fold
                                    |
                                    v
    [3. Model Benchmarking & GridSearchCV Optimization]
       -> Logistic Regression (Balanced) | Decision Tree (Balanced) | Random Forest (Balanced)
       -> 3-Fold GridSearchCV (scoring='f1') -> Tuned Decision Tree (max_depth=8, min_samples_split=5)
                                    |
                                    v
    [4. Explainability & Model Serialization]
       -> Top Driver Analysis: subscription_length (33.44%) + vehicle_age (30.46%)
       -> Exported insurance_claim_final_model.pkl & insurance_claim_encoder.pkl (joblib)

---

## Dataset Overview & Feature Groups (`58,592` Records)

| Feature Category | Columns Included | Count | Engineering Treatment |
| :--- | :--- | :---: | :--- |
| **Identifier (Dropped)** | `policy_id` (`58,592` unique IDs) | 1 | Dropped prior to modeling to prevent overfitting |
| **Policy & Demographics** | `subscription_length` (mean `6.11`), `customer_age` (mean `44.82`) | 2 | Retained as continuous numerical features |
| **Geographic Exposure** | `region_density` (numerical), `region_code` (categorical) | 2 | Numerical density + one-hot encoded region indicators |
| **Vehicle Specifications** | `vehicle_age` (mean `1.39`), `airbags`, `displacement`, `cylinder`, `turning_radius`, `length`, `width`, `gross_weight`, `ncap_rating` | 9 | Retained as continuous/ordinal numerical features |
| **Categorical & Safety Specs** | `segment`, `model`, `fuel_type`, `max_torque`, `max_power`, `engine_type`, `rear_brakes_type`, `transmission_type`, `steering_type`, plus 17 binary safety flags (`is_esc`, `is_brake_assist`, `is_tpms`, etc.) | 26 | One-hot encoded (`handle_unknown='ignore'`) into binary features |
| **Target Variable** | `claim_status` (`0`: `54,844` [93.60%] \| `1`: `3,748` [6.40%]) | 1 | Stratified binary classification target |

---

## Experimental Results & Model Comparison (`11,719` Test Policies)

| Model | Hyperparameters | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `class_weight='balanced'`, `max_iter=1000` | 56.97% | 8.79% | 61.07% | 0.1537 | 0.6255 | `[[6218, 4751], [292, 458]]` |
| **Decision Tree (Baseline)** | `max_depth=8`, `class_weight='balanced'` | 54.03% | 9.17% | **69.47%** | **0.1621** | **0.6331** | `[[5811, 5158], [229, 521]]` |
| **Random Forest** | `n_estimators=100`, `class_weight='balanced'` | 92.81% | 12.80% | 2.13% | 0.0366 | 0.5748 | `[[10860, 109], [734, 16]]` |
| **Tuned Decision Tree (Selected)** | `GridSearchCV` (`max_depth=8`, `min_samples_split=5`, `cv=3`, `scoring='f1'`) | 54.03% | 9.17% | **69.47%** | **0.1621** | **0.6331** | `[[5811, 5158], [229, 521]]` |

### Key Analytical Takeaways
* **Resolving the Accuracy Paradox:** While Random Forest achieved `92.81%` overall accuracy, its confusion matrix (`TP = 16`, `FN = 734`) shows it missed `97.9%` of actual claims. The tuned Decision Tree captured **521 out of 750 test claims (69.47% Recall)** while maintaining the highest **F1-Score (0.1621)** and **ROC-AUC (0.6331)**.
* **Top Predictive Claim Drivers (Feature Importance):**
  1. `subscription_length`: **33.44%** (`0.3344`)
  2. `vehicle_age`: **30.46%** (`0.3046`)
  3. `customer_age`: **8.12%** (`0.0812`)
  4. `displacement`: **5.44%** (`0.0544`)
  5. `gross_weight`: **4.49%** (`0.0449`)
  6. `region_density`: **4.48%** (`0.0448`)

---

## Repository Structure

    |-- data/
    |   `-- Insurance claims data.csv
    |-- notebooks/
    |   `-- Insurance_Claim_Prediction.ipynb
    |-- .gitignore
    |-- README.md
    `-- requirements.txt

---

## How to Run Locally

1. **Install Dependencies:**

       pip install -r requirements.txt

2. **Run the Notebook:**
   Open `notebooks/` in Jupyter Notebook or VS Code and run all cells to reproduce the EDA visualizations, feature encoding, model comparison table, and `.pkl` exports.

3. **Run Inference with Saved Artifacts:**

       import joblib, numpy as np

       model = joblib.load("models/insurance_claim_final_model.pkl")
       encoder = joblib.load("models/insurance_claim_encoder.pkl")

