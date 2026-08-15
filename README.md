# Bank Customer Churn Prediction

A machine learning project that predicts which bank customers are likely to churn (leave the bank), using exploratory data analysis, feature engineering, and a comparison of five classification models.

## Problem Statement

Customer churn is expensive for banks — acquiring a new customer typically costs more than retaining an existing one. This project builds a classification model that flags customers at high risk of churning, so a bank could prioritize retention efforts (offers, outreach, service improvements) toward the customers most likely to leave.

## Dataset

- **Source:** `Bank_Customer_Churn_Prediction.csv`
- **Size:** 10,000 customer records, 12 columns, no missing values
- **Target variable:** `churn` (1 = customer left, 0 = customer stayed)
- **Class balance:** ~20.4% churn rate (2,037 churned / 7,963 retained) — a moderately imbalanced classification problem
- **Features:** `credit_score`, `country`, `gender`, `age`, `tenure`, `balance`, `products_number`, `credit_card`, `active_member`, `estimated_salary`

## Approach

### 1. Exploratory Data Analysis
- Examined distributions of numeric features (credit score, age, balance, salary) split by churn using KDE plots, violin plots, and pairplots
- Analyzed churn rate by country, gender, tenure, product count, credit card ownership, and active-member status
- Built a correlation heatmap to check relationships between numeric features
- Found that churn rate rises sharply for customers holding 3+ products and for inactive members

### 2. Feature Engineering
Created five new features to give the models more signal:

| Feature | Description |
|---|---|
| `balance_per_product` | Account balance divided by number of products held |
| `salary_balance_ratio` | Estimated salary relative to account balance |
| `age_group` | Age binned into 6 groups (`<25` to `65+`) |
| `tenure_bucket` | Tenure binned into 5 groups (`0` to `10+` years) |
| `high_balance` | Flag for customers above the 75th percentile balance |

### 3. Preprocessing Pipeline
Built with `scikit-learn`'s `Pipeline` and `ColumnTransformer`:
- **Numeric features:** median imputation → standard scaling
- **Categorical features:** most-frequent imputation → one-hot encoding

### 4. Model Selection
Compared 5 classification algorithms using **5-fold stratified cross-validation** (ROC-AUC scoring):

| Model | CV ROC-AUC (mean ± std) |
|---|---|
| **Gradient Boosting** | **0.8622 ± 0.0103** (best) |
| Random Forest | 0.8489 ± 0.0127 |
| AdaBoost | 0.8462 ± 0.0133 |
| SVC | 0.8351 ± 0.0104 |
| Logistic Regression | 0.7878 ± 0.0244 |

### 5. Final Evaluation
The best model (Gradient Boosting) was evaluated on a held-out 20% test set:

| Metric | Score |
|---|---|
| Accuracy | 86.45% |
| Precision | 76.98% |
| Recall | 47.67% |
| F1-score | 58.88% |
| ROC-AUC | 0.8687 |

Also generated a confusion matrix, full classification report, and a feature importance ranking to interpret what drives the model's predictions.

### 6. Inference
The trained pipeline is saved with `joblib` (`best_churn_pipeline.pkl`) and can generate a churn prediction and probability for a new, unseen customer.

## Tech Stack

- **Language:** Python
- **Data handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Modeling:** scikit-learn (Pipeline, ColumnTransformer, GridSearchCV-ready, cross-validation)
- **Model persistence:** joblib

## Project Structure

```
├── Bank_Customer_Churn_Analysis.ipynb   # Full analysis, feature engineering, modeling, evaluation
├── Bank_Customer_Churn_Prediction.csv   # Dataset
├── best_churn_pipeline.pkl              # Saved trained pipeline (generated on run)
└── README.md
```

## How to Run

1. Clone the repo and install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib
   ```
2. Open the notebook:
   ```bash
   jupyter notebook Bank_Customer_Churn_Analysis.ipynb
   ```
3. Run all cells top to bottom. This will:
   - Load and explore the data
   - Engineer features
   - Train and compare 5 models via cross-validation
   - Evaluate the best model on the test set
   - Save the trained pipeline to `best_churn_pipeline.pkl`
   - Predict churn probability for a sample new customer

## Key Takeaways

- Customers holding 3 or more products, and inactive members, showed the highest churn risk.
- Gradient Boosting outperformed Logistic Regression, Random Forest, AdaBoost, and SVC on cross-validated ROC-AUC.
- The model achieves strong precision (77%) but moderate recall (48%), meaning it's conservative about flagging churn — a reasonable starting point that could be tuned further (e.g., adjusting the classification threshold or using class weighting) depending on whether the business prioritizes catching more churners or minimizing false alarms.

## Possible Future Improvements

- Hyperparameter tuning with `GridSearchCV`
- Handling class imbalance explicitly (SMOTE, class weights)
- Threshold tuning to improve recall
- Deploying the model behind a simple API for real-time scoring
