# Customer Churn Analysis using Logistic Regression

By Adrija Kundu , B.Tech CSE, 5th Semester

## 🎯 Problem Statement
Predict which telecom customers are likely to churn so that the company can retain them before they leave. It is a binary classification problem (1 = churn, 0 = stay).

## 📂 Dataset
| File | Contents |
|---|---|
| `churn_data.csv` | Tenure, contract, billing, charges, churn |
| `customer_data.csv` | Gender, senior citizen, partner, dependents |
| `internet_data.csv` | Internet service and add-ons |
| `Telecom_Churn_Data_Dictionary.csv` | Column meanings |

7,043 customers, merged on `customerID`; 7,032 used after cleaning.

## 🛠️ Tech Stack
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, statsmodels, Jupyter / Google Colab

## 🔄 Workflow
Merge → Clean → EDA → Encode and scale → RFE → GLM with p-value and VIF checks → Threshold selection → Test evaluation → Cross-validation, cost, lift and risk bands

## 📊 Results (test set, threshold 0.30)
| Metric | Value |
|---|---|
| ROC AUC | 0.828 |
| Accuracy | 0.741 |
| Recall | 0.720 |
| Precision | 0.522 |
| Specificity | 0.749 |

## 💡 Key Insights
- 📅 Month-to-month contracts churn at 42.7%, two-year contracts at 2.8%.
- 🌐 Fiber optic users have 2.24 times the churn odds of DSL users.
- ⏳ First-year customers churn at 47.7%.
- 🔥 The riskiest 30% of customers include about 65% of churners.

## 🚀 How to Run
1. Keep the notebook and the four CSV files in the same folder.
2. Install: `pip install pandas numpy matplotlib seaborn scikit-learn statsmodels notebook`
3. Open `Customer_Churn_Analysis.ipynb` and choose **Restart & Run All**.

In Google Colab, upload the CSV files first.

## 📁 Output
Running the notebook creates `churn_risk_scores.csv`, which lists test customers by churn probability.
