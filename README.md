# 💳 Credit Score Classification — Multi-class ML Study

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow)](https://catboost.ai/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()

> **End-to-end multi-class classification project** — classifying customers into **Poor / Standard / Good** credit score categories using ~93K real-world bank records. Covers the full ML lifecycle: messy raw data → aggressive cleaning → feature engineering → model comparison across Random Forest, XGBoost, and CatBoost.

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Preprocessing Pipeline](#-preprocessing-pipeline)
- [Models & Results](#-models--results)
- [Tech Stack](#-tech-stack)
- [Setup & Usage](#-setup--usage)
- [Key Learnings](#-key-learnings)

---

## 🎯 Problem Statement

Financial institutions need fast, objective credit assessments to manage risk. Manual scoring is costly, inconsistent, and hard to scale. This project builds a **3-class ML classifier** that predicts whether a customer's credit score should be categorised as **Poor**, **Standard**, or **Good** based on 21 financial and behavioural features.

**Business goal:** Automate credit risk segmentation to support faster and more consistent lending decisions at scale.

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | [Kaggle — Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) |
| Raw rows | ~100,000 records |
| Rows after cleaning | ~92,761 |
| Features (raw) | 28 columns |
| Features (final) | 21 (after dropping non-informative & redundant) |
| Target | `Credit_Score` — Poor / Standard / Good |
| Each customer | 8 monthly records |
| Unique customers | 12,500 |

### Target Class Distribution

![Credit Score Class Distribution](results/plots/credit_score_class_distribution.png)

The dataset is **imbalanced**: Standard (53%), Poor (29%), Good (18%) — an important modelling consideration.

### Raw Features

| Feature | Type | Notes |
|---|---|---|
| Age | Numerical (dirty) | Stored as string, contains `-500` errors |
| Annual_Income | Numerical (dirty) | Stored as string with `_` suffixes |
| Monthly_Inhand_Salary | Numerical | 15K missing values |
| Num_Bank_Accounts | Integer | Contains `-1` error codes |
| Num_Credit_Card | Integer | Contains outliers (>50) |
| Interest_Rate | Integer | - |
| Num_of_Loan | Numerical (dirty) | Contains `-100` error codes |
| Delay_from_due_date | Integer | - |
| Num_of_Delayed_Payment | Numerical (dirty) | - |
| Changed_Credit_Limit | Numerical (dirty) | Contains `_` placeholders |
| Num_Credit_Inquiries | Float | - |
| Credit_Mix | Categorical | Contains `_` placeholders |
| Outstanding_Debt | Numerical (dirty) | - |
| Credit_Utilization_Ratio | Float | - |
| Credit_History_Age | String | Format: "X Years and Y Months" |
| Payment_of_Min_Amount | Categorical | Contains `NM` placeholders |
| Total_EMI_per_month | Float | - |
| Amount_invested_monthly | Numerical (dirty) | - |
| Payment_Behaviour | Categorical | Contains `!@9#%8` placeholders |
| Monthly_Balance | Numerical | - |
| Type_of_Loan | Categorical | Multi-label free text |
| Occupation | Categorical | Contains `_______` placeholders |

> **Dropped before modelling:** `ID`, `Name`, `SSN`, `Month`, `Customer_ID`, `Monthly_Inhand_Salary` (highly correlated with Annual_Income)

---

## 🗂 Project Structure

```
credit-score-classification/
│
├── 📓 notebooks/
│   └── credit_score_classification.ipynb  # Full analysis notebook
│
├── 🐍 src/
│   ├── preprocessing.py                   # Full cleaning & feature engineering pipeline
│   ├── models.py                          # RF, XGBoost, CatBoost training & evaluation
│   └── utils.py                           # Metrics, plots, evaluation helpers
│
├── 📁 data/
│   └── README.md                          # How to download via Kaggle API
│
├── 📈 results/
│   ├── model_comparison.csv               # Accuracy summary of all 3 models
│   └── plots/                             # All EDA and evaluation plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔍 Exploratory Data Analysis

### Categorical Feature Distributions

**Credit Mix** — the quality of the customer's mix of credit products:

![Credit Mix Distribution](results/plots/credit_mix_distribution.png)

**Payment of Minimum Amount** — whether customers pay at least the minimum due:

![Payment of Min Amount](results/plots/payment_of_min_amount_distribution.png)

**Payment Behaviour** — spending pattern and payment value category:

![Payment Behaviour](results/plots/payment_behaviour_distribution.png)

`Low_spent_Small_value_payments` is the most common behaviour (~23K), followed by `High_spent_Medium_value_payments` (~16K). 7,037 entries had the corrupt placeholder `!@9#%8` and were replaced with NaN before imputation.

### Correlation Analysis

![Full Correlation Heatmap](results/plots/correlation_heatmap_full.png)

The heatmap over all 16 numerical features reveals multicollinearity worth investigating.

![Annual Income vs Monthly Salary](results/plots/annual_income_vs_monthly_salary_correlation.png)

`Annual_Income` and `Monthly_Inhand_Salary` are highly correlated (as expected — salary is derived from income). `Monthly_Inhand_Salary` was **dropped** to remove the redundancy and reduce noise.

---

## ⚙️ Preprocessing Pipeline

This was the most complex part of the project. The raw dataset had numerous real-world data quality issues that required systematic handling:

### Stage 1 — Drop Noise Columns

| Dropped Column | Reason |
|---|---|
| `ID`, `Name`, `SSN` | Unique identifiers — no predictive value |
| `Month` | Time index — not used in static classification |
| `Customer_ID` | Identifier — used only for groupby imputation, then dropped |

### Stage 2 — Fix Wrong Data Types

14 columns were stored as `object` (string) despite being numerical. This was caused by corrupt entries like `"2_"`, `"15__"`, `"-500"`. Steps taken:
- Detected corrupted placeholder values (`_`, `!@9#%8`, `NM`, `_______`)
- Replaced corrupt strings with `np.nan`
- Stripped remaining `_` suffixes
- Cast all columns to `float64`

### Stage 3 — Per-Customer Imputation

Each of the 12,500 customers has **8 monthly records**. Stable attributes (Age, Annual Income, Occupation) were imputed using the **customer's own mode/median** via `groupby('Customer_ID')`:

```python
train.Age = train.groupby('Customer_ID').Age.transform(lambda x: x.mode()[0])
```

This is more accurate than global imputation and preserves customer-level patterns.

### Stage 4 — Remove Systematic Errors

| Issue | Action |
|---|---|
| `Num_Bank_Accounts == -1` (21 rows) | Dropped — always -1, clearly erroneous |
| `Num_of_Loan == -100` (3,876 rows) | Dropped — always -100, clearly erroneous |
| `Num_Bank_Accounts > 50` | Dropped — unrealistic value |
| `Num_Credit_Card > 50` | Dropped — unrealistic value |

### Stage 5 — KNN Imputation for Remaining Nulls

Used `KNNImputer` for remaining missing values in numerical columns — better than mean imputation for correlated financial features.

### Stage 6 — Mode Imputation for Categorical Nulls

Used `SimpleImputer(strategy='most_frequent')` for: `Occupation`, `Type_of_Loan`, `Credit_Mix`, `Credit_History_Age`, `Payment_of_Min_Amount`, `Payment_Behaviour`.

### Stage 7 — Correlation-Based Feature Removal

Dropped `Monthly_Inhand_Salary` after confirming high correlation with `Annual_Income`.

### Stage 8 — Scaling & Encoding

| Step | Method |
|---|---|
| Numerical scaling | `StandardScaler` — zero mean, unit variance |
| Categorical encoding | `LabelEncoder` per column |
| Target encoding | `Poor → 0`, `Good → 1`, `Standard → 2` |

---

## 🏆 Models & Results

### Accuracy Summary

| Rank | Model | Accuracy | Macro F1 |
|---|---|---|---|
| 🥇 1 | **Random Forest** | **80%** | **0.78** |
| 🥈 2 | XGBoost | 76% | 0.74 |
| 🥈 2 | CatBoost | 76% | 0.74 |

### Random Forest — Classification Report

```
              precision    recall  f1-score   support

   Poor  (0)     0.78      0.81      0.80      5293
   Good  (1)     0.75      0.73      0.74      3251
Standard  (2)    0.82      0.81      0.82     10009

    accuracy                         0.80     18553
   macro avg     0.79      0.78      0.78     18553
```

**Confusion Matrix:**

![Random Forest Confusion Matrix](results/plots/random_forest_confusion_matrix.png)

### XGBoost — Classification Report

```
              precision    recall  f1-score   support

   Poor  (0)     0.76      0.75      0.75      5293
   Good  (1)     0.68      0.68      0.68      3251
Standard  (2)    0.79      0.80      0.79     10009

    accuracy                         0.76     18553
```

**Confusion Matrix:**

![XGBoost Confusion Matrix](results/plots/xgboost_confusion_matrix.png)

### CatBoost — Classification Report

```
              precision    recall  f1-score   support

   Poor  (0)     0.76      0.73      0.75      5293
   Good  (1)     0.68      0.68      0.68      3251
Standard  (2)    0.78      0.79      0.79     10009

    accuracy                         0.76     18553
```

**Confusion Matrix:**

![CatBoost Confusion Matrix](results/plots/catboost_confusion_matrix.png)

### Key Observation

Random Forest outperforms both gradient boosting methods here. This is likely due to the dataset's moderate size (~93K rows) and relatively clean signal after preprocessing — scenarios where Random Forest's variance-averaging generalises well without overfitting. The "Good" class is hardest to classify correctly across all models, consistent with it being the minority class.

---

## 🛠 Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `pandas`, `numpy` | Latest | Data manipulation |
| `matplotlib`, `seaborn` | Latest | Visualization |
| `scikit-learn` | ≥1.1 | RandomForest, preprocessing, metrics, KNNImputer |
| `xgboost` | ≥1.7 | XGBoost classifier |
| `catboost` | ≥1.2 | CatBoost classifier |

---

## ⚙️ Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification.git
cd credit-score-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Follow the instructions in [`data/README.md`](data/README.md) to download via the Kaggle API.

### 4. Run the notebook
```bash
jupyter notebook notebooks/credit_score_classification.ipynb
```

Or open in **Google Colab** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

## 💡 Key Learnings

- **Per-customer groupby imputation** is significantly more accurate than global imputation when the dataset has longitudinal structure (multiple records per entity)
- **Corrupt placeholder values** (`_`, `!@9#%8`, `NM`, `-100`) in real-world data must be systematically detected and handled before type conversion — not after
- **KNN imputation** preserves feature correlations better than mean/median for financially correlated columns
- **Dropping correlated features** (Annual_Income + Monthly_Inhand_Salary) reduces noise and prevents the model from double-counting the same signal
- **Random Forest outperforming CatBoost/XGBoost** on this dataset is a reminder that simpler ensemble methods often win on moderately-sized tabular data with clean features
- **Standard class dominance** (~53%) means macro-averaged F1 is more informative than accuracy — always report both

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 Author

**Mahesh Jakkala**
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/mahesh-jakkala-6632b330b/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/MaheshJakkala)


