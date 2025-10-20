# Loan Default Prediction: Lending Club Data

## Project Overview

This project explores how machine learning can help lending institutions evaluate whether a borrower is likely to fully repay a loan or default (charge off). Using Lending Club's historical loan data, the goal is to build a model that predicts loan outcomes and supports smarter, data‑driven lending decisions.

## Business Objective

Financial institutions face high risks when approving loans. Every loan that defaults represents a direct loss, while overly strict approval criteria can reduce profits and customer trust. This project uses historical data to predict the likelihood that a borrower will repay a loan. The insights from this model can help risk management teams:

* Identify high‑risk applicants early.
* Automate parts of the loan approval process.
* Minimize false positives (loans given to risky applicants).

## Dataset

**Source:** [Lending Club dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
**Size:** ~2 million approved loan records (subsampled to ~250,000 for modeling)
**Key Features:**

* **loan_amnt:** The amount of money requested by the borrower.
* **term:** Duration of the loan (36 or 60 months).
* **int_rate:** Interest rate assigned to the loan.
* **grade / sub_grade:** Creditworthiness categories defined by the lender.
* **emp_length:** Length of borrower employment.
* **home_ownership:** Home ownership status.
* **annual_inc:** Annual income.
* **dti:** Debt‑to‑income ratio.
* **revol_bal / mort_acc / fico_avg:** Borrower credit history details.
* **loan_status_mapped:** Target variable (1 = fully paid, 0 = charged off).

## Approach

### 1. Data Preparation

* Removed missing and irrelevant features.
* Converted categorical features (e.g., `home_ownership`, `term`, `emp_length`) using custom mapping and transformation functions.
* Scaled numeric features using `StandardScaler`.
* Encoded categorical features with one‑hot encoding.

### 2. Feature Engineering

* Combined FICO score ranges into a single `fico_avg` feature.
* Mapped employment length from strings (e.g., "10+ years") to numeric values.
* Standardized term and ownership features for consistent model input.

### 3. Modeling

Tested and compared several supervised learning models:

* **Logistic Regression** — strong baseline, interpretable, fast.
* **Random Forest Classifier** — handles nonlinearities, robust to noise.
* **XGBoost Classifier** — gradient boosting model for high accuracy.

Used **GridSearchCV** with stratified 5‑fold cross‑validation to tune hyperparameters and optimize **precision**, the most important metric for reducing false positives.

### 4. Evaluation Metrics

* **Precision:** Focused on minimizing false positives (approving risky loans).
* **Recall:** Measures how well the model identifies all paying customers.
* **F1‑Score:** Balance between precision and recall.
* **Confusion Matrix:** Visual check of prediction distribution.

## Results

| Model               | Precision | F1‑Score | Comments                                                       |
| :------------------ | :-------- | :------- | :------------------------------------------------------------- |
| Logistic Regression | **0.90**  | 0.76     | Best overall trade‑off between interpretability and precision. |
| Random Forest       | 0.82      | 0.72     | Strong model, slightly slower, less interpretable.             |
| XGBoost             | 0.82      | 0.73     | Competitive but more computationally expensive.                |

**Chosen Model:** Logistic Regression

* Achieved ~90% precision on test data.
* Fast, reliable, and interpretable.
* Ideal for integration into a real‑world credit screening pipeline.

## Key Feature Insights

**Top Positive Predictors (higher likelihood of repayment):**

* Loan Grade A and Subgrade A1
* Borrowers from Oregon, Washington, and Maine

**Top Negative Predictors (higher likelihood of default):**

* Borrowers from Louisiana, Oklahoma, Arkansas
* High interest rate loans

These findings suggest that regional and credit grade factors have strong predictive power for loan repayment behavior.

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/<your-username>/lending-club-loan-prediction.git
   cd lending-club-loan-prediction
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebook:

   ```bash
   jupyter notebook project_2_lending_club.ipynb
   ```
4. Run all cells to reproduce preprocessing, model training, and evaluation.

## Future Improvements

* Explore additional engineered features like credit utilization trends.
* Test additional algorithms like LightGBM or CatBoost.
* Rebalance the dataset to improve recall for underrepresented outcomes.

---

*This project was completed as part of the Flatiron School Machine Learning/AI program. 