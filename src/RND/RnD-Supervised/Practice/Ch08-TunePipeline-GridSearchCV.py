"""
  **Challenge 8 — Tune a Pipeline with GridSearchCV**  
  **Step 1/3 · Define the candidates · Completed: 0**  
  *Practical extension combining imputation, Ridge regression, and hyperparameter tuning.*

  In Challenge 7, you manually compared two imputation strategies. 
  Now the bank wants to compare **both the imputation strategy and Ridge’s regularization strength automatically**.

  Reuse your existing `X_train` and `y_train`.

  Write code to:

  1. Create a pipeline named `pipeline` with:
    - `"imputer"` → `SimpleImputer()`
    - `"scaler"` → `StandardScaler()`
    - `"ridge"` → `Ridge()`
  2. Create a parameter grid named `param_grid` that tries:
    - Imputation: `"mean"` and `"median"`
    - Ridge `alpha`: `0.1`, `1.0`, `10.0`, and `100.0`

  **Hint:** To configure a step inside a pipeline, use its name followed by two underscores:

  ```python
  "step_name__parameter_name"
  ```

  Share your pipeline and parameter grid. We’ll run the search in Step 2.
"""
print("-----------------------------------------------------------START-------------------------------------------")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge   
from sklearn.metrics import root_mean_squared_error , r2_score
from sklearn.preprocessing import StandardScaler



rng = np.random.default_rng(42)
n = 500

income = rng.uniform(2500, 12000, n)
expenses = rng.uniform(800, 3500, n)
loan_amount = rng.uniform(5000, 50000, n)

repayment = (
    0.08 * income
    - 0.05 * expenses
    + 0.006 * loan_amount
    + rng.normal(0, 40, n)
)

df = pd.DataFrame({
    
    "monthly_income": income,
    "monthly_expenses": expenses,
    "loan_amount": loan_amount,
    "monthly_repayment": repayment
})

# Simulate incomplete application fields.
for column in ["monthly_income", "monthly_expenses"]:
    missing_rows = rng.choice(n, size=50, replace=False)
    df.loc[missing_rows, column] = np.nan
    
    
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="monthly_repayment"),
    df["monthly_repayment"],
    test_size=0.2,
    random_state=42
)


pipeline = Pipeline([
  ("imputer", SimpleImputer(strategy="mean")),
  ("scaler", StandardScaler() ),
  ("ridge", Ridge())
])

param_grid = {
  "imputer__strategy": ["mean", "median"],
  "ridge__alpha": [0.1, 1.0, 10.0, 100.0]
}
print("-----------------------------------------------------------2-------------------------------------------")
"""
  **Your pipeline and parameter grid are correct.** The step names match the parameter prefixes. Setting the initial imputer strategy to `"mean"` is fine—the search will try both.

  **Challenge 8 — Tune a Pipeline with GridSearchCV**  
  **Step 2/3 · Run the search · Completed: 1**

  Add code to:

  1. Import `GridSearchCV`.
  2. Create `KFold(n_splits=5, shuffle=True, random_state=42)`.
  3. Configure `GridSearchCV` with:
    - Your `pipeline` and `param_grid`
    - The K-fold splitter
    - `scoring="neg_root_mean_squared_error"`
    - `n_jobs=-1`
  4. Fit the search using **`X_train` and `y_train`**.
  5. Print:
    - `best_params_`
    - **Positive** best CV RMSE: `-search.best_score_`

  Keep `X_test` aside for Step 3.

  **Quick check:** With 2 strategies, 4 alpha values, and 5 folds, how many CV fits will the search perform, excluding the final refit?

  Share your code and output.
"""

from sklearn.model_selection import GridSearchCV

cv = KFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)
search.fit(X_train, y_train)

print(f"Best Parameter: {search.best_params_}")
print(f"Positive best CV RMSE: {abs(search.best_score_)}")

print("-----------------------------------------------------------3-------------------------------------------")

"""
**Your code is correct.** `abs(search.best_score_)` works here; `-search.best_score_` makes the conversion from negative RMSE clearer.

The search selected **mean imputation and `alpha=1.0`**, with CV RMSE **$78.18**. It performed **2 × 4 × 5 = 40 CV fits**, then one final refit.

**Challenge 8 — Tune a Pipeline with GridSearchCV**  
**Step 3/3 · Evaluate the selected model · Completed: 2**

Unlike `cross_val_score()`, **`GridSearchCV` automatically refits the winning pipeline on all training data** by default. You can predict immediately.

Write code to:

1. Predict on `X_test` using `search.predict(X_test)`.
2. Print test **RMSE** and **R²**.
3. Print the selected Ridge model’s coefficients using:

   ```python
   search.best_estimator_.named_steps["ridge"].coef_
   ```

**Concept check:** Because the pipeline scales features, do these coefficients describe a **$1 increase** or a **one-standard-deviation increase** in each input feature, holding the others fixed?

Share your code, output, and answer.
"""
y_pred = search.predict(X_test)
test_rmse = root_mean_squared_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)
print(f"Test RMSE: {test_rmse}")
print(f"Test R²: {test_r2}")

print("Selected Ridge model coefficients:", search.best_estimator_.named_steps["ridge"].coef_)



"""
  **Your code is correct. Challenge 8: coding completed, 3/3 steps.**

Test RMSE is **$71.55**, with **R² = 0.9257**—almost identical to your earlier unregularized model. Ridge hasn’t shown a meaningful improvement here.

Because you used `StandardScaler`, the coefficients describe a **one-standard-deviation increase** in each feature, holding the others fixed:

| Feature | Change in predicted repayment |
|---|---:|
| Monthly income | +$200.32 |
| Monthly expenses | −$39.37 |
| Loan amount | +$72.77 |

The standard deviations come from the **imputed training features**.

**Challenge 8 — Final concept check**

Why could you call `search.predict(X_test)` immediately after `search.fit()`, while `cross_val_score()` required you to fit a final model separately?
  
"""