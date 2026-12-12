# ChurnIQ — Customer Churn Prediction & Analytics Platform

**ChurnIQ** is an end-to-end machine learning portfolio platform for analyzing telecom customer attrition, comparing classification pipelines without data leakage, and operationalizing churn risk estimates through an interactive **Streamlit** analytics dashboard.

> **Disclaimer:** This is a newly created portfolio demonstration project trained on public sample data. Predictions are statistical estimates from a demonstration model—not guaranteed future outcomes or claims of production deployment.

---

## Business Problem

Acquiring a new telecommunications subscriber typically costs substantially more than retaining an existing customer. Identifying accounts at elevated risk of leaving—especially during early tenure or on flexible month-to-month contracts—enables customer success teams to prioritize targeted retention offers rather than applying blanket discounts.

---

## Project Overview

ChurnIQ implements the complete data science lifecycle:
1. **Reproducible Data Acquisition & Cleaning** (`scripts/download_data.py`, `src/data_loader.py`)
2. **Exploratory Data Analysis** (`notebooks/01_exploratory_data_analysis.ipynb`)
3. **Leakage-Free Preprocessing & Model Selection** (`src/preprocessing.py`, `src/train.py`, `notebooks/02_model_development.ipynb`)
4. **Comprehensive Evaluation & Reporting** (`src/evaluate.py`, `reports/metrics.json`, `reports/figures/*.png`)
5. **Interactive Risk Scoring & Batch CSV Dashboard** (`app.py`, `src/predict.py`, `src/visualizations.py`)

---

## Dataset Source & Attribution

- **Source:** [IBM Sample Data Sets — Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- **License:** Apache License 2.0
- **Size & Schema:** **7,043** customer records, **21** raw columns (`customerID`, 19 demographic/account/service features, and binary `Churn` target).
- **Reproducible Acquisition:** Run `python scripts/download_data.py` to download and validate the dataset locally into `data/raw/Telco-Customer-Churn.csv`.

---

## Technology Stack

- **Data & ML:** Python 3.12, Pandas, NumPy, Scikit-learn, Joblib
- **Visualization & Notebooks:** Matplotlib, Seaborn, Plotly, Jupyter (`nbformat`, `nbclient`, `ipykernel`)
- **Application UI:** Streamlit
- **Testing & CI:** Pytest, GitHub Actions

---

## Machine Learning Workflow

```mermaid
flowchart LR
    Raw[IBM Telco CSV<br/>7,043 rows] --> Clean[Schema Validation & Cleaning<br/>Drop ID · Coerce TotalCharges]
    Clean --> Split[Stratified 80/20 Split<br/>Train: 5,634 · Test: 1,409]
    Split --> CV[5-Fold Stratified CV + GridSearchCV<br/>ColumnTransformer Fit Inside Folds]
    CV --> Select[Select Best Pipeline by CV ROC-AUC<br/>Gradient Boosting]
    Select --> Test[Single Evaluation on Untouched Test Split]
    Test --> Artifacts[Persist models/churn_model.joblib<br/>& reports/metrics.json]
    Artifacts --> UI[ChurnIQ Streamlit App<br/>Single & Batch CSV Risk Scoring]
```

---

## Exploratory Data Analysis Findings

Measured directly from the 7,043 cleaned records (`reports/eda_summary.json`):

- **Class Imbalance:** **26.54%** churn rate (`1,869` churned vs `5,174` retained).
- **Data Quality:** `0` duplicate `customerID` entries; **11** records with `tenure = 0` contained blank `TotalCharges` strings coerced to `NaN` for train-only median imputation.
- **Contract Type:** `Month-to-month` accounts exhibit **42.71%** churn, compared to **11.27%** for `One year` and **2.83%** for `Two year` contracts.
- **Tenure & Charges:** Median tenure for churned customers is **10.0 months** vs **38.0 months** for retained customers; median monthly charge is **\$79.65** (churned) vs **\$64.43** (retained).
- **Payment Method:** `Electronic check` shows **45.29%** churn vs **15.24%** for automatic credit card and **16.71%** for automatic bank transfer.
- **Service Subscriptions:** `Fiber optic` internet subscribers churn at **41.89%** (vs **18.96%** DSL); customers lacking `OnlineSecurity` (**41.77%**) or `TechSupport` (**41.64%**) churn at nearly triple the rate of subscribers who have those add-ons (**14.61%** and **15.17%**).

| EDA Churn Distribution | Key Churn Drivers |
| --- | --- |
| ![Churn Distribution](reports/figures/eda_churn_distribution.png) | ![Key Drivers](reports/figures/eda_key_drivers.png) |

---

## Preprocessing & Leakage Prevention

- **Identifier Exclusion:** `customerID` is stripped before preprocessing and never enters feature matrices.
- **Train-Only Imputation & Encoding:** `ColumnTransformer` (`src/preprocessing.py`) applies `SimpleImputer(strategy="median")` to numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`) and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` to categorical columns inside scikit-learn `Pipeline`s—fitted strictly on training folds.
- **Scaling & Imbalance Handling:** Numeric features are scaled with `StandardScaler` for Logistic Regression, `class_weight="balanced"` is used for Logistic Regression and Random Forest, and balanced `compute_sample_weight` weights are passed for Gradient Boosting.

---

## Model Comparison & Actual Results

All candidate models were tuned via 5-fold Stratified Cross-Validation on the **5,634-row training split** (`random_state=42`) and evaluated once on the untouched **1,409-row test split** at threshold `0.50`:

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Baseline (`most_frequent`) | 0.5000 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |
| Logistic Regression (`C=5.0`) | 0.8462 | 0.7388 | 0.5052 | 0.7834 | 0.6143 | 0.8409 | 0.6279 |
| Random Forest (`depth=10, trees=150`) | 0.8469 | 0.7551 | 0.5262 | 0.7781 | 0.6278 | 0.8432 | 0.6561 |
| **Gradient Boosting (`lr=0.1, depth=2, n=100`)** | **0.8497** | **0.7424** | **0.5095** | **0.7914** | **0.6199** | **0.8458** | **0.6622** |

### Selected Model & Justification

- **Selected Model:** **Gradient Boosting** (`GradientBoostingClassifier(learning_rate=0.1, max_depth=2, n_estimators=100)` with balanced sample weights).
- **Justification:** Achieved the highest **5-fold Stratified CV ROC-AUC (`0.8497`)** and **CV PR-AUC (`0.6684`)** during training-split cross-validation without touching the test set. On the untouched test split, it maintained strong ranking and recall (`0.8458` ROC-AUC, `0.6622` PR-AUC, `0.7914` recall, confusion matrix `[[750, 285], [78, 296]]`), catching 296 of 374 actual churners.

---

## Generated Evaluation Charts

| Model Comparison | ROC Curves |
| --- | --- |
| ![Model Comparison](reports/figures/model_comparison.png) | ![ROC Curves](reports/figures/roc_curves.png) |

| Precision-Recall Curves | Confusion Matrix |
| --- | --- |
| ![PR Curves](reports/figures/pr_curves.png) | ![Confusion Matrix](reports/figures/confusion_matrix.png) |

![Top Feature Importances](reports/figures/feature_importance.png)

---

## Installation, Training & Dashboard Usage

### 1. Setup Virtual Environment & Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux, run `source .venv/bin/activate`.)*

### 2. Download Dataset & Train Models

```bash
python scripts/download_data.py
python -m src.train
```

This saves the selected Joblib pipeline to `models/churn_model.joblib`, metrics to `reports/metrics.json`, and charts to `reports/figures/`.

### 3. Launch the ChurnIQ Streamlit Dashboard

```bash
streamlit run app.py
```

- **Individual Prediction:** Open the **Single Prediction** tab, adjust customer attributes and the sidebar risk threshold (`0.10–0.90`), and view estimated probability, risk tier (`Low <35%`, `Medium 35–65%`, `High >=65%`), and data-supported retention suggestions.
- **Batch CSV Scoring:** Open **Batch CSV Scoring**, download the 15-row sample CSV or upload your own CSV matching the Telco schema, and export scored results.

### 4. Run Automated Tests

```bash
pytest -v
```

---

## Project Structure

```text
customer-churn-prediction/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_development.ipynb
├── reports/
│   ├── eda_summary.json
│   ├── metrics.json
│   └── figures/
│       ├── confusion_matrix.png
│       ├── eda_churn_distribution.png
│       ├── eda_correlations.png
│       ├── eda_key_drivers.png
│       ├── feature_importance.png
│       ├── model_comparison.png
│       ├── pr_curves.png
│       └── roc_curves.png
├── screenshots/.gitkeep
├── scripts/download_data.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   └── visualizations.py
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   ├── test_data_loader.py
│   ├── test_evaluate.py
│   ├── test_predict.py
│   └── test_preprocessing.py
├── .gitignore
├── README.md
├── app.py
└── requirements.txt
```

---

## Automated Test & Verification Results

- **Pytest Suite (`pytest -v`):** **10 passed in 11.51s** covering dataset schema validation, whitespace/duplicate handling, leakage-free `ColumnTransformer` imputation, evaluation metrics/plots, single/batch predictions, and Streamlit `AppTest` smoke testing.
- **Executed Notebooks:** Both `01_exploratory_data_analysis.ipynb` and `02_model_development.ipynb` executed end-to-end via `nbclient` against the 7,043-row IBM Telco dataset.
- **Live Streamlit Health & Prediction Checks:** Verified `GET /_stcore/health` (`200 ok`), `GET /` (`200`), and live single/batch inference using `models/churn_model.joblib`.
- **Screenshots:** Live browser screenshots were not captured because Chrome remote debugging (`DevToolsActivePort`) was unavailable in the environment.

---

## Model Limitations, Bias & Leakage Considerations

- **Historical Snapshot Bias:** Models are trained on a single static telecom sample (`7,043` customers) and may not generalize without recalibration to different regions, pricing structures, or post-campaign shifts.
- **Balanced Weighting Calibration:** Using `class_weight="balanced"` / balanced sample weights improves recall on the minority churn class (`0.7914`) at the expense of moderate precision (`0.5095`), shifting predicted probabilities upward compared to unweighted priors.
- **Correlation vs. Causation:** High feature importance (e.g., `Contract_Month-to-month`, `Electronic check`) reflects observational correlation in historical data, not guaranteed causal proof that switching a billing method alone prevents churn.

---

## Future Improvements

- Add probability calibration (`CalibratedClassifierCV` isotonic/sigmoid) so predicted scores map closely to empirical churn rates.
- Add per-customer SHAP explanations for local feature attribution inside the Single Prediction tab.
- Add scheduled data drift and performance monitoring workflows.
