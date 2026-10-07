# Loan Risk Assessment Model

**Loan approval classification and risk scoring on 20,000 loan applications, built with the CRISP-DM framework**

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange) ![Status](https://img.shields.io/badge/status-portfolio%20project-green)

## Overview

FinTech Innovations works with traditional banks that still decide loan applications through slow, inconsistent manual review. This project builds two models on 20,000 historical applications (35 columns):

| Track | Target | Purpose |
|---|---|---|
| **Classification** | `LoanApproved` (0 = Denied, 1 = Approved) | Automated approve/deny pre-screening |
| **Regression** | `RiskScore` (28.8 to 84.0) | Continuous risk signal for loan officers on borderline cases |

Together they support a **three-tier decision flow**: auto-approve clearly good applications, auto-deny clearly bad ones, and send the middle band to a human reviewer. This reduces officer workload while keeping human oversight and an audit trail.

## Key Results

All figures are on the 4,000-row held-out test set unless noted.

### Classification: tuned Logistic Regression

ROC-AUC is **0.994** (5-fold CV 0.9937, test 0.9938). The business outcome depends heavily on the decision threshold, because approving a defaulter ($50,000) costs 6.25x more than rejecting a good applicant ($8,000).

| Decision threshold | Precision (Approved) | Recall (Approved) | Business cost |
|---|---|---|---|
| 0.50 (default) | 0.93 | 0.92 | $4,124,000 |
| **0.87 (cost-optimal)** | **0.98** | **0.77** | **$2,344,000** |

The 0.87 threshold was chosen on out-of-fold predictions from the **training** set, then evaluated once on the test set. It cuts the test business cost by about 43%, at the price of approving fewer good applicants (recall 0.77, below the 0.80 target set at the start of the project). That is the intended trade-off: more good loans go to manual review, fewer bad loans get approved.

### Regression: Linear Regression baseline

| Metric | 5-fold CV | Test |
|---|---|---|
| R² | 0.7787 | 0.7790 |
| RMSE | 3.65 | 3.66 |
| MAE | 2.87 | 2.85 |

A mean-only baseline has RMSE of about 7.78, so the linear model roughly halves the error.

### Model comparison (5-fold stratified CV, training set, balanced class weights)

| Model | ROC-AUC | Recall |
|---|---|---|
| **Logistic Regression** | **0.9936 ± 0.0011** | **0.9665 ± 0.0080** |
| Random Forest | 0.9756 ± 0.0028 | 0.7683 ± 0.0168 |
| Decision Tree | 0.8366 ± 0.0088 | 0.7427 ± 0.0180 |

The recall figures are at the default 0.5 cutoff with `class_weight='balanced'`. Grid search then selected `class_weight=None` (best ROC-AUC), which is why the tuned model's test recall at 0.5 is 0.92.

### What drives the decision

In the logistic regression (standardised features, positive coefficient = more likely approved), the largest effects are:

- **Lower approval likelihood:** `TotalDebtToIncomeRatio` (strongest), `BankruptcyHistory`, `InterestRate`, `PreviousLoanDefaults`, unemployment, larger `LoanAmount`
- **Higher approval likelihood:** `AnnualIncome`, `TotalAssets`, longer `LengthOfCreditHistory`

`CreditScore` ranks mid-table and carries an unexpected negative sign. This is probably multicollinearity with income and credit-history variables and should be investigated before the coefficients are explained to stakeholders.

## Business Context

| Stakeholder | Need |
|---|---|
| Loan officers | Decision support that reduces workload without removing oversight |
| Applicants | Fast, fair, consistent decisions |
| Risk management | Lower default rates and losses |
| Compliance / legal | Explainable, auditable decisions (ECOA, Fair Lending) |
| Senior leadership | Maximise good loans approved, minimise defaults |

| Error | Meaning | Cost |
|---|---|---|
| False positive | Approving a loan that defaults | $50,000 |
| False negative | Rejecting a creditworthy applicant | $8,000 |

This asymmetry is why accuracy is not used as a headline metric (a model that always denies scores 76.1% accuracy) and why a custom business-cost metric and threshold tuning are part of the evaluation.

## Methodology (CRISP-DM)

1. **Business understanding:** stakeholders, cost matrix, success criteria (ROC-AUC > 0.85, recall > 0.80).
2. **Data understanding:** shape, types, missingness, target distributions, approval rates by category.
3. **Data preparation:** cleaning, feature typing, redundancy removal, leakage-safe preprocessing pipeline.
4. **Modelling:** three classifiers plus a linear regression baseline, all inside full sklearn pipelines.
5. **Evaluation:** cross-validation, grid search, held-out test evaluation, cost-based threshold selection, feature ablation.
6. **Deployment recommendations:** tiered decision flow, threshold choice, fairness checks.

### Exploratory findings

- 23.9% of applications are approved (76.1% denied).
- **Education level** is the strongest categorical split: approval rises from about 15% (High School) to about 46% (Doctorate).
- **Bankruptcy history** roughly halves approval (about 11% vs about 25%).
- **Unemployed** applicants are approved less often (about 18% vs about 24% for employed); self-employed applicants are slightly higher (about 28%).
- Marital status and loan purpose show almost no difference in approval rate.

### Data preparation

- `AnnualIncome` was stored as strings like `"$39,948.00"`; symbols were stripped and the column converted to numeric.
- `BankruptcyHistory` mapped from Yes/No to 1/0. There are no duplicate rows.
- **Missing values** appear in three columns with no row-level clustering: `MaritalStatus` (6.65%, mode), `EducationLevel` (4.50%, mode), `SavingsAccountBalance` (2.86%, median).
- **Redundant features dropped** (|r| > 0.85): `Experience` (vs `Age`), `MonthlyIncome` (vs `AnnualIncome`), `NetWorth` (vs `TotalAssets`).
- **Stratified 80/20 split** (`random_state=42`) keeps the class balance identical in train and test.

### Preprocessing pipeline

Everything runs inside a `ColumnTransformer` within a `Pipeline`, so imputers and scalers are fitted on training folds only.

| Feature type | Columns | Treatment |
|---|---|---|
| Numerical (23) | Age, AnnualIncome, CreditScore, LoanAmount, ... | Median impute, `StandardScaler` |
| Nominal (4) | MaritalStatus, EmploymentStatus, HomeOwnershipStatus, LoanPurpose | Most-frequent impute, `OneHotEncoder(drop='first')` |
| Ordinal (1) | EducationLevel | Most-frequent impute, `OrdinalEncoder` (High School < Associate < Bachelor < Master < Doctorate) |
| Binary (2) | BankruptcyHistory, PreviousLoanDefaults | Passthrough |

### Modelling and tuning

- **Classifiers:** Logistic Regression (interpretable, suited to regulated lending), Decision Tree, Random Forest, validated with `StratifiedKFold(5)`.
- **Tuning:** `GridSearchCV` over `C` in {0.01, 0.1, 1, 10} and `class_weight` in {balanced, None}, scored on ROC-AUC. Best: `C=10`, `class_weight=None`, `solver='liblinear'`.
- **Threshold:** swept from 0.05 to 0.95 on out-of-fold training predictions, minimising the dollar cost function.
- **Regression:** `LinearRegression` in the same preprocessing pipeline.

Logistic Regression beating the tree models suggests a largely linear decision boundary, which is typical of synthetic data generated from scoring rules.

### Feature ablation

| Feature set | CV ROC-AUC |
|---|---|
| All features | 0.9937 |
| Without `Age` and `MaritalStatus` | 0.9932 |
| Without pricing columns (`InterestRate`, `BaseInterestRate`, `MonthlyLoanPayment`, `TotalDebtToIncomeRatio`) | 0.9724 |
| Without both | 0.9718 |

Removing the two demographic features costs almost nothing, which makes a strong case for dropping them. The pricing columns carry real signal, but some may only be known after a loan is priced, so their availability at decision time needs to be confirmed.

## Getting Started

```bash
pip install pandas numpy matplotlib seaborn scikit-learn missingno jupyter
jupyter notebook
```

Place `financial_loan_data.csv` in the project root, open `financial_loan_risk.ipynb`, and run all cells from the top.

## Recommendations

1. **Deploy as a three-tier system.** Auto-approve above the high-confidence cutoff, auto-deny at the low end, and route the band in between to loan officers with the `RiskScore` as decision support. Set the lower cutoff according to reviewer capacity.
2. **Use the cost-based threshold, not 0.5.** About 0.87 minimises expected cost on this data. Re-derive it on real data with calibrated probabilities.
3. **Remove `Age` and `MaritalStatus`.** They are ECOA-sensitive and add almost nothing to performance. Then run a disparate-impact analysis, since other features (for example credit history length) can still act as proxies.
4. **Confirm pricing features are available at decision time** before relying on them.

## Limitations

- **Synthetic data.** The near-perfect ROC-AUC reflects clean, rule-generated data and will not carry over to real portfolios.
- **Label definition.** `LoanApproved` records a past decision, not observed repayment. A model trained on it learns to imitate those decisions, including any bias in them.
- **Recall target.** At the cost-optimal threshold, recall (0.77) is below the original 0.80 goal. The target and the cost objective pull in different directions and the business must choose.
- **Pricing features** may be set after the approval decision, which would be a form of leakage.
- **No fairness metrics computed yet** (demographic parity, equalised odds).
- **Coefficient interpretation:** the negative `CreditScore` coefficient is counter-intuitive and likely reflects collinearity.
- **Regression is a linear baseline only.**

## Future Work

| Improvement | Expected benefit |
|---|---|
| Random Forest / XGBoost regressor | Capture non-linear risk patterns |
| Probability calibration | Makes the cost-based threshold more trustworthy |
| Regularisation or VIF check on credit-related features | Stabilise and explain coefficients |
| Time-based train/test split | More realistic production estimate |
| Fairness audit (e.g. AIF360) | Regulatory confidence |

## Tech Stack

Python, pandas, NumPy, scikit-learn (Pipeline, ColumnTransformer, GridSearchCV), matplotlib, seaborn, missingno, Jupyter

## Author

Kimberly
