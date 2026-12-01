"""
    Challenge 6 — Loan Repayment Prediction with Missing Data
Step 1/4 · Prepare and inspect the data
From your updated PDF: “Imputing” and “Imputing Within a scikit-learn Pipeline.”

A bank wants to predict monthly repayment. Some applications have missing income or expense values. You need to retain these applications and build preprocessing that learns replacement values from training data.

Run this dataset setup:

Your task—write the next part:
1. Separate features into X and the repayment target into y.
2. Split into 80% training / 20% testing, using random_state=42.
3. Print the training and test feature shapes.
4. Print the number of missing values per column in X_train.
Keep the missing values for now; we’ll handle them in Step 2.

Share your code and printed output. If you get stuck, ask for a hint.
"""
print("-----------------------------------------------------------START-------------------------------------------")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression   
from sklearn.metrics import root_mean_squared_error , r2_score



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
print("------------------ Ch06 Part1 --------------------")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("Missing values per column in X_train:")
print(X_train.isna().sum())
print("Missing values per column in X_test:")
print(X_test.isna().sum())

"""
**Challenge 6 — Loan Repayment Prediction with Missing Data**  
**Step 2/4 · Build and inspect the pipeline · Completed: 1**

The bank needs predictions even when income or expenses are missing. Use **training-column means** to fill those gaps.

Write code to:

1. Import `SimpleImputer`, `Pipeline`, and `LinearRegression`.
2. Create `model_pipeline` with these steps:
   - `"imputer"` → `SimpleImputer(strategy="mean")`
   - `"regressor"` → `LinearRegression()`
3. Fit the pipeline using `X_train` and `y_train`.
4. Access the fitted imputer through:
   ```python
   model_pipeline.named_steps["imputer"]
   ```
5. Print its `statistics_` alongside the feature names.
6. Transform `X_test` using that fitted imputer and print the total remaining missing values.

**Concept check:** Why should replacement means come from `X_train` rather than the entire dataset?

Share your code and output.
"""

print("------------------ Ch06 Part 2 --------------------")

model_pipeline = Pipeline([
    ("imputer" , SimpleImputer(strategy="mean")),
    ("regressor", LinearRegression())
])
model_pipeline.fit(X_train, y_train)

# Access the fitted imputer through:
imputer = model_pipeline.named_steps["imputer"]
print("Imputer statistics:", imputer.statistics_)


X_test_imputed = imputer.transform(X_test)
print("Remaining missing values in X_test after imputation:", np.isnan(X_test_imputed).sum())


print("Print statistics:")
print(pd.Series(imputer.statistics_, index=X_train.columns))

"""
Challenge 6 — Loan Repayment Prediction with Missing Data
Step 3/4 · Evaluate predictions · Completed: 2

The bank now asks: “How well does this model predict repayment on unseen applications?”

Write code to:
1. Predict using model_pipeline.predict(X_test). Pass the original test features—the pipeline handles imputation.
2. Calculate and print RMSE and R².
3. Print the first five actual repayments alongside their predictions.
Share your code, output, and a one-sentence interpretation of RMSE.

Carryover concept check: Why must the replacement means come only from training data?
"""
print("------------------ Ch06 Part 3 --------------------")
y_pred = model_pipeline.predict(X_test)
rmse = root_mean_squared_error(y_test, y_pred)
print (f"RMSE:{rmse}")

r2_value = r2_score(y_test, y_pred)
print (f"R2 value:{r2_value}")

comparison = pd.DataFrame(
    {"Actual": y_test, "Predicted": y_pred}
 )

print(f"first five actual repayment {comparison.head(5)} ")


"""
**Challenge 6 — Loan Repayment Prediction with Missing Data**  
**Step 4/4 · Predict for incomplete applications · Completed: 3**

Three new applications arrive:

```python
new_applications = pd.DataFrame({
    "monthly_income": [5000, np.nan, 8000],
    "monthly_expenses": [1500, 2000, np.nan],
    "loan_amount": [15000, 25000, 30000]
})
```

Write code to:

1. Predict repayment for all three using the **already fitted pipeline**.
2. Display the original applications alongside a `"predicted_repayment"` column.
3. Print `imputer.statistics_` before and after prediction to check that the learned means remain unchanged.

**Business question:** Why might predictions for applications with missing income be less reliable?

Share your code and output.

"""
print("------------------ Ch06 Part 4 --------------------")
new_applications = pd.DataFrame({
    "monthly_income": [5000, np.nan, 8000],
    "monthly_expenses": [1500, 2000, np.nan],
    "loan_amount": [15000, 25000, 30000]
})


print ("Means before prediction:",imputer.statistics_ )
y_new_pred = model_pipeline.predict(new_applications)


new_applications["predicted_repayment"] = y_new_pred

print(new_applications)
print("Means after prediction:", imputer.statistics_)

