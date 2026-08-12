# 🏦 Bank Customer Churn Prediction

Predicting which bank customers are likely to churn (close their account) using customer demographic and financial data, with a focus on translating model results into actionable business recommendations.

## 🎯 Business Problem

Customer acquisition is significantly more expensive than retention. This project analyzes ~10,000 bank customers to identify which segments are at highest risk of churning, so the bank can proactively target retention efforts rather than reacting after customers leave.

**Overall churn rate: ~20.4%**

## 📊 Dataset

- Source: [Bank Customer Churn Dataset](https://www.kaggle.com/) (Kaggle)
- 10,000 rows, 14 columns (no missing values)
- Features: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- Target: `Exited` (1 = churned, 0 = retained)

## 🔍 Exploratory Data Analysis — Key Insights

| Factor | Finding |
|---|---|
| 🌍 Geography | Germany has ~32% churn vs ~16% for France/Spain — roughly double |
| 👤 Gender | Female customers churn more (25%) than male customers (16.5%) |
| ⚡ Activity status | Inactive members churn nearly 2x more than active members (27% vs 14%) |
| 🎂 Age | Churned customers are older on average (44 vs 37), with the full distribution shifted higher, not just the mean |
| 💰 Balance | Churned customers hold higher balances (₹91K vs ₹73K) — the bank's highest-value customers are leaving |

![Churn by Geography](images/geography_churn.png)
![Age Distribution by Churn](images/age_boxplot.png)

## ⚙️ Approach

1. **Preprocessing**: Dropped identifier columns (RowNumber, CustomerId, Surname), one-hot encoded Geography and Gender, stratified 80-20 train-test split, standardized features for the linear model
2. **Modeling**: Compared three classifiers — Logistic Regression (baseline/interpretable), Random Forest, and XGBoost
3. **Evaluation**: Used F1 score and ROC-AUC over accuracy, since the dataset is imbalanced (~80/20) and accuracy alone would reward a model that just predicts "no churn" for everyone

## 📈 Results

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 80.8% | 0.28 | 0.77 |
| **Random Forest** | **86.5%** | **0.58** | **0.85** |
| XGBoost | 85.4% | 0.58 | 0.83 |

Random Forest and XGBoost substantially outperform Logistic Regression — Logistic Regression correctly identified only 76 of 407 actual churners in the test set, while Random Forest identified 188 and XGBoost 205.

## 🧠 Feature Importance (Random Forest)

Top drivers of churn according to the model: **Age, Estimated Salary, Credit Score, and Balance**. Notably, `IsActiveMember`, `Geography`, and `Gender` — which looked like strong signals in simple groupby analysis — carry much less weight once all features are considered together. This highlights the difference between surface-level EDA patterns and true multivariate drivers.

![Feature Importance](images/feature_importance.png)

## 💡 Business Recommendations

1. 🎯 **Target older, higher-balance customers** with retention offers — this segment is both highest-risk and highest-value to lose
2. 🇩🇪 **Investigate the Germany market specifically** — churn rate there is double other regions, suggesting a localized service, pricing, or competitive issue
3. 📣 **Re-engagement campaigns for inactive members** — while not the top model feature, activity status remains a clear behavioral signal and an easy lever to act on
4. 📌 Prioritize retention spend using model risk scores rather than broad demographic assumptions, since some intuitive EDA patterns (geography, gender) don't hold up as strongly under the full model

## 🛠️ Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn

## 📁 Project Structure

```
bank-churn-prediction/
├── data/
│   └── Churn_Modelling.csv
├── notebooks/
│   └── bank.py
├── images/
│   ├── geography_churn.png
│   ├── age_boxplot.png
│   └── feature_importance.png
├── README.md
└── requirements.txt
```
