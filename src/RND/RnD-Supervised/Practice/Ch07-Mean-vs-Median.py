"""
**Challenge 7 — Compare Mean and Median Imputation**  
**Step 1/3 · Compare validation performance · Completed: 0**  
*Additional practical extension of your imputation and cross-validation material.*

The bank asks: **“Would median imputation produce better predictions than mean imputation?”**

Using your existing `X_train` and `y_train`, write code to:

1. Create `KFold(n_splits=5, shuffle=True, random_state=42)`.
2. Loop over imputation strategies `"mean"` and `"median"`.
3. For each, build a pipeline containing `SimpleImputer` and `LinearRegression`.
4. Evaluate the **whole pipeline** with `cross_val_score`, using:
   ```python
   scoring="neg_root_mean_squared_error"
   ```
5. Negate the returned scores to obtain positive RMSE values. Print each strategy’s **mean RMSE and standard deviation**.

Keep `X_test` untouched while comparing strategies.
Share your code and output.
"""
print("-----------------------------------------------------------START-------------------------------------------")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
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

cv = KFold(n_splits=5 , shuffle=True, random_state=42)

for strategy in ["median", "mean"]:
  model_pipeline = Pipeline([
      ("imputer" , SimpleImputer(strategy=strategy)),
      ("regressor", LinearRegression())
  ])
  scores = cross_val_score(model_pipeline,X_train, y_train,cv=cv, scoring="neg_root_mean_squared_error")
  rmse_scores = -scores
  print(f"Strategy: {strategy}")
  print(f"Mean RMSE: {rmse_scores.mean():.4f}")
  print(f"Standard Deviation: {rmse_scores.std():.4f}")
  print()
  
# Results:
#   Strategy: median
#   Mean RMSE: 78.2170
#   Standard Deviation: 11.7614

#   Strategy: mean
#   Mean RMSE: 78.1795
#   Standard Deviation: 11.6441

## Remember: lower mean RMSE means better validation performance; 
##         a lower standard deviation means less variation across folds.

print("-----------------------------------------------------------Part 2-------------------------------------------")

"""
**Challenge 7 — Compare Mean and Median Imputation**  
**Step 2/3 · Fit the selected pipeline · Completed: 1**

Choose **mean imputation** for this exercise.

Write code to:

1. Create a new pipeline named `final_model` containing mean imputation and linear regression.
2. Fit it on **all of `X_train` and `y_train`**.
3. Predict on `X_test`.
4. Print the test **RMSE and R²**.

**Concept check:** Does `cross_val_score()` leave your original `model_pipeline` fitted, or does it train separate copies for the folds?

"""
final_model = Pipeline([
    ("imputer" , SimpleImputer(strategy="mean")), 
    ("regressor", LinearRegression())  
])
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

test_rmse = root_mean_squared_error(y_test, y_pred)
print(f"Test RMSE: {test_rmse:.4f}")

test_r2 = r2_score(y_test, y_pred)
print(f"Test R²: {test_r2:.4f}")


print("-----------------------------------------------------------Part 3-------------------------------------------")
"""
  Challenge 7 — Compare Mean and Median Imputation
  Step 3/3 · Explain the results · Completed: 2

  Your manager asks:
  “Cross-validation RMSE was $78.18, but test RMSE is $71.47. Does this prove the model improved after cross-validation?”

  Answer briefly:
  1. Why might these scores differ even though the pipeline uses the same settings?
  Answer:
          1. Different scores don’t prove the model improved.
        - Each CV model trained on 320 rows and was evaluated on 80 validation rows.
        - Your final model trained on 400 rows and was evaluated on 100 different test rows.
        More training data can help, and the test rows may happen to be easier. These scores alone cannot tell us which explains the difference. 
        Cross-validation evaluates models; it doesn’t improve them automatically.
          
  
  2. Should we now try more strategies and repeatedly select whichever scores best on X_test? Why or why not?
  
  answer: 
        2. Don’t repeatedly choose models based on test scores.

      That would let test results influence your choices, gradually fitting your decisions to that particular test set. Its score would become an overly optimistic evaluation.

      Use cross-validation on training data to choose, then test data for the final evaluation.
  
"""
