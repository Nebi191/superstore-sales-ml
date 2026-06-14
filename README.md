# 🛒 Superstore ML Series

A progression of 4 machine learning projects built on the same dataset — each asking a different business question and applying a different ML paradigm. The dataset is the Superstore sales data (2015–2018, ~9,800 rows).

---

## Dataset

| Feature | Detail |
|---|---|
| Source | Superstore Sales (Kaggle) |
| Rows | 9,800 orders |
| Period | January 2015 – December 2018 |
| Key columns | Order Date, Sales, Category, Segment, Region, Customer ID |

---

## Project Overview

| # | Project | Question | Paradigm | Best Metric |
|---|---|---|---|---|
| 1 | Time Series Forecasting | What will weekly sales be next month? | Regression | RMSE: 4,878 |
| 2 | Customer Segmentation + Churn | Which customers will stop buying? | Clustering + Classification | ROC-AUC: 0.84 |
| 3 | Category-Level Forecasting | How will each product category perform? | Multi-model Regression | Tech R²: 0.72 |
| 4 | Anomaly Detection | Which orders are suspicious? | Unsupervised + Supervised | ROC-AUC: 0.9995 |

---

## Project 1 — Time Series Sales Forecasting

**Question:** Can we predict weekly store sales using historical patterns?

**Approach:**
- Aggregated 9,800 orders into 209 weekly time series points
- Prophet as baseline model
- Feature engineering: lag_1, lag_2, lag_4, rolling_mean_4, rolling_mean_12, rolling_std_4, week, year
- LightGBM with TimeSeriesSplit GridSearchCV

**Key Finding:** Monthly aggregation (31 rows) caused severe overfitting (Test R²: 0.34). Switching to weekly aggregation (198 rows) resolved this, bringing Test R² to 0.58.

**Results:**

| Model | Test RMSE | Test R² |
|---|---|---|
| Prophet (baseline) | 6,440 | — |
| LightGBM (monthly) | 18,112 | 0.35 |
| LightGBM (weekly, manual) | 4,842 | 0.59 |
| **LightGBM (weekly, GridSearch)** | **4,878** | **0.58** |

**SHAP Insight:** `rolling_mean_4` (last 4 weeks average) was the dominant feature — the model primarily asks "what is the recent momentum?" `week` encoded seasonality, confirming the November sales spike seen in every year of the dataset.

**Notebooks:** `project1_forecasting/01_eda.ipynb` → `02_preprocessing_fe.ipynb` → `03_prophet_baseline.ipynb` → `04_lightgbm_model.ipynb` → `05_shap.ipynb`

---

## Project 2 — Customer Segmentation + Churn Prediction

**Question:** Which customers are at risk of churning within 90 days?

**Approach:**
- RFM (Recency, Frequency, Monetary) feature engineering per customer
- KMeans clustering (k=4, selected via Elbow + Silhouette analysis)
- Churn label: `Recency > 90 days = churned`
- One-hot encoding of cluster labels (ordinal encoding caused data leakage)
- LightGBM classifier with StratifiedKFold GridSearchCV

**Segments Found:**

| Segment | Count | Profile |
|---|---|---|
| At Risk | 274 (34%) | Silent recently, moderate history |
| Champions | 233 (29%) | Recent, frequent, high spend |
| Loyal | 199 (25%) | Regular buyers, moderate spend |
| Lost | 87 (11%) | Long inactive, low value |

**Results:**

| Metric | Value |
|---|---|
| ROC-AUC | 0.84 |
| PR-AUC | 0.80 |
| Recall (threshold=0.40) | 0.82 |
| Precision (threshold=0.40) | 0.67 |

Threshold lowered from 0.50 to 0.40 to prioritize Recall — missing a churning customer is more costly than a false alarm.

**SHAP Insight:** `cluster_2` (Loyal segment) was the most influential feature — Loyal customers are harder to predict than Champions, and their ambiguity drives most of the model's decisions.

**Notebooks:** `project2_churn/01_eda.ipynb` → `02_churn_label.ipynb` → `03_shap.ipynb`

---

## Project 3 — Category-Level Multi-Model Forecasting

**Question:** How will Furniture, Office Supplies, and Technology sales perform individually?

**Approach:**
- Separate weekly time series per category (~195–198 rows each)
- Key feature: `total_sales` (overall store weekly sales added as context feature)
- Separate GridSearchCV per category (each found different optimal hyperparameters)
- LightGBM vs XGBoost comparison per category

**Critical Finding:** Adding `total_sales` as a feature dramatically improved Technology R² from 0.36 to 0.60 — categories don't operate independently; overall store momentum signals category-level demand.

**Results:**

| Category | Algorithm | Test RMSE | Test R² |
|---|---|---|---|
| Furniture | LightGBM | 1,955 | 0.55 |
| Office Supplies | XGBoost | 2,004 | 0.52 |
| **Technology** | **XGBoost** | **2,259** | **0.72** |

XGBoost outperformed LightGBM for Technology and Office Supplies — level-wise tree growth handles volatile series better than leaf-wise in this context.

**SHAP Insight:** `total_sales` ranked #1 for all three categories. Technology showed the largest SHAP magnitude, confirming its high sensitivity to overall market conditions.

**Notebooks:** `project3_category/01_eda.ipynb` → `02_feature_engineering.ipynb` → `03_lightgbm_models.ipynb` → `04_shap.ipynb`

---

## Project 4 — Sales Anomaly Detection

**Question:** Which orders show suspicious patterns consistent with fraud?

**Approach:**
- Feature engineering: Sales, Ship_Days (Order → Ship date delta), Category, Region, Segment, Ship Mode (label encoded)
- Isolation Forest (contamination=0.05) for unsupervised anomaly labeling
- LightGBM classifier to explain *why* orders were flagged
- SHAP for feature-level fraud attribution

**Isolation Forest Logic:** Points that are easy to isolate (short path length in random trees) are anomalies. Normal orders cluster together; fraudulent ones sit alone in feature space.

**Anomaly Profile:**

| Feature | Normal | Anomaly |
|---|---|---|
| Avg Sales | $158 | $1,622 (10× higher) |
| Avg Ship Days | 4.0 days | 2.4 days (faster) |
| Top Category | — | Furniture (46%), Technology (43%) |

**Results:**

| Metric | Value |
|---|---|
| Anomalies detected | 489 (5% of orders) |
| LightGBM ROC-AUC | 0.9995 |
| Recall (anomaly class) | 0.99 |

> Note: High LightGBM accuracy is expected — the model is explaining Isolation Forest's decision boundaries, not learning from independent labels. The value lies in SHAP explainability.

**SHAP Insight:** `Sales` showed the longest right tail (+20 SHAP) — high-value orders are the strongest anomaly signal. `Region` ranked #1 overall, indicating that certain region/category combinations are inherently sparse in feature space and flag easily.

**Business Recommendation:** Fraud prevention efforts should focus on Furniture and Technology categories, particularly high-value orders with unusually fast shipping.

**Notebooks:** `project4_anomaly/01_isolation_forest.ipynb` → `02_lightgbm_explainer.ipynb` → `03_shap.ipynb`

---

## Tech Stack

```
Python 3.x
pandas, numpy
scikit-learn
lightgbm, xgboost
prophet
shap
matplotlib, seaborn
joblib
streamlit (multi-page app — coming)
```

---

## Repo Structure

```
superstore-sales-ml/
├── data/
│   ├── train.csv
│   ├── weekly_features.csv
│   ├── rfm_segments.csv
│   ├── anomaly_labeled.csv
│   └── *.pkl (trained models)
├── project1_forecasting/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_fe.ipynb
│   ├── 03_prophet_baseline.ipynb
│   ├── 04_lightgbm_model.ipynb
│   └── 05_shap.ipynb
├── project2_churn/
│   ├── 01_eda.ipynb
│   ├── 02_churn_label.ipynb
│   └── 03_shap.ipynb
├── project3_category/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_lightgbm_models.ipynb
│   └── 04_shap.ipynb
├── project4_anomaly/
│   ├── 01_isolation_forest.ipynb
│   ├── 02_lightgbm_explainer.ipynb
│   └── 03_shap.ipynb
├── streamlit_app/         ← coming
└── README.md
```

---

## Setup

```bash
git clone https://github.com/Nebi191/superstore-sales-ml
cd superstore-sales-ml
pip install -r requirements.txt
```

Run any notebook independently — each loads its data from `../data/`.

---

## Key Learnings Across Projects

**Data granularity matters more than model complexity.** Monthly aggregation produced severe overfitting in Project 1; weekly data solved it without changing the algorithm.

**Feature context beats feature quantity.** Adding `total_sales` in Project 3 improved Technology R² by 24 points — one meaningful feature outperformed several weaker ones.

**Encoding matters for tree models.** Using cluster label integers as ordinal features caused the churn model to misinterpret segment ordering. One-hot encoding resolved the confusion.

**Unsupervised + supervised is more explainable than either alone.** Isolation Forest detects anomalies; LightGBM + SHAP explains them. The combination enables actionable business decisions.