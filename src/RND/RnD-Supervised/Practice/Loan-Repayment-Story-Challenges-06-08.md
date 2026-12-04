# Loan Repayment Prediction Story — Challenges 6–8

## Shared scenario

A fictional bank wants to predict a borrower's monthly repayment in dollars. Challenges 6, 7, and 8 reuse the same dataset and progressively improve the workflow. Challenges 1–5 used different scenarios and datasets.

| Variable | Role | Meaning |
|---|---|---|
| monthly_income | Input feature X | Monthly income in dollars |
| monthly_expenses | Input feature X | Monthly expenses in dollars |
| loan_amount | Input feature X | Total loan amount in dollars |
| monthly_repayment | Target y | Monthly repayment to predict, in dollars |

## How we generated the practice data

We created 500 fictional borrowers with a fixed NumPy random seed of 42:

- Income: uniformly sampled between $2,500 and $12,000.
- Expenses: uniformly sampled between $800 and $3,500.
- Loan amount: uniformly sampled between $5,000 and $50,000.

```python
repayment = (
    0.08 * income
    - 0.05 * expenses
    + 0.006 * loan_amount
    + rng.normal(0, 40, n)
)
```

This formula defines our synthetic learning problem. Income and loan amount have positive effects; expenses have a negative effect, holding the other inputs fixed. Random noise makes predictions imperfect. These assumptions are invented for practice, not real bank repayment rules or causal findings.

After generating the target, we replaced 50 income values and 50 expense values with NaN. The affected rows can overlap. We split the data into 400 training rows and 100 test rows with random_state=42.

## Challenge 6 — Predict with incomplete applications

**Business question:** How can the bank predict repayment when some inputs are missing?

We built a pipeline containing SimpleImputer(strategy="mean") and LinearRegression(). Fitting the pipeline learned replacement means from training data, filled missing training values, and trained the regression model.

| Feature | Learned training mean |
|---|---:|
| monthly_income | 7206.015966 |
| monthly_expenses | 2110.004576 |
| loan_amount | 27407.087446 |

The loan-amount mean was stored even though that feature had no missing values. Prediction reused these means without refitting the imputer. It left the original DataFrame's NaN values unchanged.

Test results: RMSE = $71.4718; R² = 0.9259.

| Income | Expenses | Loan amount | Predicted repayment |
|---:|---:|---:|---:|
| 5000 | 1500 | 15000 | 420.52 |
| Missing | 2000 | 25000 | 624.18 |
| 8000 | Missing | 30000 | 709.05 |

**Lesson:** Put imputation inside the pipeline and learn replacements from training data. Missing income reduces information about that applicant; the training mean may differ substantially from their true income.

## Challenge 7 — Compare mean and median imputation

**Business question:** Which replacement strategy leads to better predictions?

- Mean: replace a missing value with that feature's training average.
- Median: replace it with that feature's training middle value. Extreme values affect it less than the mean.

We compared both pipelines with KFold(n_splits=5, shuffle=True, random_state=42) and cross_val_score(), using scoring="neg_root_mean_squared_error". Negating the returned scores produced positive RMSE values.

| Strategy | Mean validation RMSE | Standard deviation across folds |
|---|---:|---:|
| Median | 78.2170 | 11.7614 |
| Mean | 78.1795 | 11.6441 |

The $0.0375 difference was tiny. Neither strategy showed a clear practical advantage; we selected mean for the exercise.

Each fold trained on 320 rows and validated on 80 rows. The complete pipeline was fitted separately within each fold, preventing validation values from influencing imputation.

**Important distinction:** cross_val_score() trains separate copies and returns scores. It does not fit the original pipeline. We therefore fitted final_model on all 400 training rows before predicting on the 100 test rows.

Final test results: RMSE = $71.4718; R² = 0.9259.

The lower test RMSE does not prove cross-validation improved the model. Training sizes and evaluation rows differed. Use validation to choose settings; do not repeatedly select settings based on test performance.

## Challenge 8 — Tune a pipeline automatically

**Business question:** Can we jointly choose imputation and regularization settings?

```python
pipeline = Pipeline([
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler()),
    ("ridge", Ridge())
])

param_grid = {
    "imputer__strategy": ["mean", "median"],
    "ridge__alpha": [0.1, 1.0, 10.0, 100.0]
}
```

GridSearchCV evaluated 8 combinations across 5 folds: 40 CV fits. With its default refit=True, it then fitted the winning pipeline once on all training rows.

- Selected imputation: mean.
- Selected Ridge alpha: 1.0.
- Best mean CV RMSE: $78.1784.
- Test RMSE: $71.5516.
- Test R²: 0.9257.

Unlike cross_val_score(), the fitted GridSearchCV object can predict immediately because it refits the selected pipeline by default:

```python
y_pred = search.predict(X_test)
```

Ridge added a penalty on large coefficients. Scaling made feature units comparable for that penalty. In this example, Ridge did not meaningfully outperform the earlier linear regression.

## Understanding the learned coefficients

```python
search.best_estimator_.named_steps["ridge"].coef_
# [200.31588994, -39.37201326, 72.77262743]
```

- best_estimator_: the winning fitted pipeline.
- named_steps["ridge"]: its fitted Ridge model.
- coef_: the learned feature weights, in input-column order.

| Feature | Predicted repayment change per one-standard-deviation increase |
|---|---:|
| monthly_income | +$200.32 |
| monthly_expenses | -$39.37 |
| loan_amount | +$72.77 |

Hold the other features fixed when interpreting each coefficient. Standard deviations are learned from the imputed training features. These weights are not percentages or effects per $1. They differ from the original synthetic formula because inputs were scaled and the model was fitted to noisy, incomplete data with regularization. The intercept supplies the remaining baseline part of the prediction.

## What the evaluation numbers mean

- RMSE measures the square root of average squared prediction errors, in dollars. Larger errors receive more weight. It is not mean absolute error.
- R² compares squared errors with a mean-prediction baseline. Our test R² near 0.926 describes explained variation on this sample; it is not classification accuracy.
- CV standard deviation describes variation across fold scores; it is not a confidence interval.
- These are synthetic-data results, not evidence that the model is ready for a real bank.

## Workflow to remember

Define features and target → split training/test data → compare complete pipelines using training-data cross-validation → select settings → fit on all training data → evaluate on the held-out test set → predict new applications.

**Current progress:** Challenges 6–8 coding steps completed. Review focus: why cross_val_score() requires a separate final fit, while GridSearchCV refits its best estimator by default.
