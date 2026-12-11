# Credit Risk Scoring: Loan Default Prediction

A machine learning project that predicts whether a loan applicant will repay or default, helping lenders make faster, more consistent and data-driven credit decisions.

---

## Business Problem

Banks and loan companies lose money when borrowers fail to repay. Approving a risky applicant causes direct financial loss. Rejecting a good applicant means lost revenue and a lost customer. Manual review is slow and inconsistent between analysts.

This project estimates each applicant's probability of default from their application and credit history. A credit team can use it to:

- Screen applications quickly and prioritise the risky ones for manual review
- Set risk-based decisions: approve, review or decline, based on the predicted probability
- Price loans more fairly by understanding how risky each applicant is
- Reduce losses from defaults while approving more good customers
- Keep decisions consistent across all applicants and analysts

---

## Dataset

Home Credit Default Risk (Kaggle competition dataset)

| Item | Details |
|---|---|
| Training applications | ~307,000 loan applicants |
| Target | TARGET: 0 = repaid, 1 = defaulted |
| Class balance | ~92% repaid vs ~8% default (highly imbalanced) |
| Tables used | application_train, application_test, bureau |
| Information | Income, loan amount, employment, age, family, housing, external credit scores, past credit history |

---

## Machine Learning Workflow

### 1. Exploratory Data Analysis (EDA)
- Checked the dataset size and structure
- Analysed the target distribution and confirmed a severe class imbalance
- Measured missing values per column (many columns are heavily incomplete)
- Compared feature distributions for repaid and defaulted clients (external credit scores, age)
- Built a correlation heatmap to find the features most related to default

### 2. Feature Engineering
- Aggregated the credit bureau table to one row per applicant (min, max, mean and sum of credit age, overdue days, credit amount and debt)
- Created business-driven ratio features:
  - CREDIT_ANNUITY_RATIO: loan size relative to the annual payment (repayment term proxy)
  - CREDIT_GOODS_RATIO: loan amount relative to the value of the goods financed
  - BUREAU_DEBT_CREDIT_RATIO: share of existing credit still owed (safe division)
- Wrapped all of this in one reusable function so the same logic applies to training data and new applicants

### 3. Data Preparation
- Separated features and target
- 80/20 train and validation split with a fixed random seed for reproducibility
- Built a single preprocessing pipeline:
  - Numerical features: median imputation, then standard scaling
  - Categorical features: "missing" label imputation, then one-hot encoding
- Preprocessing is learned only on the training data, which prevents data leakage

### 4. Model Selection
Three model families were compared on a fast 10% stratified sample:

| Model | Notes |
|---|---|
| Random Forest | 50 trees, balanced class weights |
| XGBoost | Class imbalance handled with scale_pos_weight |
| Neural Network (MLP) | One hidden layer of 32 units |

(SVM was tested in theory but excluded because it is too slow at this data size.)
XGBoost gave the strongest result and was selected for tuning.

### 5. Hyperparameter Tuning
- GridSearchCV over n_estimators, max_depth and learning_rate
- Stratified 3-fold cross-validation to keep the 92:8 class ratio in every fold
- Optimised for ROC-AUC

### 6. Final Evaluation
- Evaluated the best pipeline on the held-out validation set
- Saved the full pipeline (preprocessing and model) as one file and tested it by reloading it and predicting on sample clients

---

## Results

| Metric | Score |
|---|---|
| Validation ROC-AUC | 0.XXXX *(replace with your result)* |
| Best parameters | *(paste your Best parameters output)* |

Subuhi:
Why ROC-AUC and not accuracy?
With about 92% of clients repaying, a model that always predicts "repaid" would score ~92% accuracy and catch no defaulters. ROC-AUC measures how well the model ranks risky applicants above safe ones, no matter how imbalanced the data is.

---

## Key Techniques Applied

- Class-imbalance handling (scale_pos_weight, stratified sampling, stratified cross-validation)
- Missing-value imputation inside a pipeline
- Feature scaling and one-hot encoding
- Domain-driven feature engineering from financial ratios and bureau history
- Multi-model comparison before tuning
- Cross-validated hyperparameter search
- Leakage-safe pipeline design
- Model persistence with joblib

---

## Important Checks in This Project

These steps matter most in any credit-risk model:

1. Check class imbalance first, because it decides the metric and the training strategy.
2. Handle missing data carefully: lenders often have incomplete applicant records.
3. Avoid data leakage: fit the preprocessing on training data only.
4. Use the right metric (ROC-AUC), not plain accuracy.
5. Validate on unseen data to estimate real-world performance.
6. Use stratified splits and folds so rare defaults are represented everywhere.
7. Compare several models instead of assuming one is best.
8. Test the saved model end to end before using it.

---

## Web Interface

The project includes a Flask web application with a professional interface for credit teams. A user enters the applicant's loan and profile details and receives:

- Probability of default
- Risk level (Low, Medium or High) with a recommended action
- Affordability metrics: loan-to-income, payment-to-income, loan-to-value and implied term

---

## Tech Stack

- Language: Python
- Data and ML: pandas, NumPy, scikit-learn, XGBoost
- Visualisation: matplotlib, seaborn
- Web: Flask, HTML, CSS, JavaScript
- Model storage: joblib

---

## Project Structure

- home_credit_loan_default_documented.ipynb: full documented analysis and modelling notebook
- app.py: prediction backend
- templates/ and static/: web interface
- model/: trained pipeline file

---

## Limitations and Responsible Use

- Model outputs are statistical estimates to support credit decisions, not replace human judgement.
- The model is trained on one public dataset, so it should be re-validated and calibrated on a lender's own data before real use.
- Lenders must follow applicable fair-lending and data-protection regulations, and should check the model for bias before using it.

---

## Future Improvements

- Add more tables (previous applications, installment payments, credit card history) for richer features
- Add model explainability (SHAP) to show which factors drive each decision
- Calibrate the probabilities and tune the approve, review and decline thresholds on business costs
- Monitor the model over time for data drift
