
"""
  ### Challenge 4: Tree Ensembles & Hyperparameter Optimization (`RandomForest` & `GridSearchCV`)

  Let's move to **Tree-based models and hyperparameter tuning**.

  **Scenario:**  
  Your marketing team wants to predict whether a customer will redeem a loyalty coupon (`coupon_redeemed`: `1` or `0`). 
  Unlike linear models, tree-based models capture **non-linear thresholds and feature interactions** without needing `StandardScaler`. However, a single decision tree easily memorizes training data. 

  To solve this, we use a **`RandomForestClassifier`** (bagging ensemble) and tune its complexity using **`GridSearchCV`**.

  ---

  ### Your Task: Step 1 (Model Setup & Baseline)

  Write a Python script that:
  1. Generates synthetic data for 300 customers:
  2. Splits into `X_train, X_test, y_train, y_test` (80/20 split, `stratify=df["coupon_redeemed"]`, `random_state=42`).
  3. Fits a baseline `RandomForestClassifier(random_state=42)` on `X_train, y_train`.
  4. Prints the model's accuracy on **`X_train`** versus **`X_test`**:
    * `baseline_rf.score(X_train, y_train)`
    * `baseline_rf.score(X_test, y_test)`

  Run this script and check the gap between the train score and test score! What does that gap indicate?
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier

np.random.seed(42)
n = 300

df = pd.DataFrame({
    "income_k": np.random.uniform(20, 120, n),
    "loyalty_score": np.random.uniform(1, 10, n),
    "distance_to_store_miles": np.random.uniform(0.5, 25, n),
    "age": np.random.randint(18, 70, n),
    "coupon_redeemed": np.random.choice([0, 1], size=n, p=[0.6, 0.4])
})

X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="coupon_redeemed"),
    df["coupon_redeemed"],
    test_size=0.2,
    stratify=df["coupon_redeemed"],
    random_state=42
)
print("----- Baseline with default parameters -----")

baseline_rf = RandomForestClassifier(random_state=42)
baseline_rf.fit(X_train, y_train)
print("Train Accuracy:", baseline_rf.score(X_train, y_train))
print("Test Accuracy:", baseline_rf.score(X_test, y_test))


# Look at those two numbers side-by-side:
# Train Accuracy: 1.0 (100%)
# Test Accuracy: 0.433 (43.3%)
# This is the textbook definition of overfitting (high variance).

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [3, 5, 8],
    "min_samples_leaf": [2, 5]
}

grid_search = GridSearchCV (
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("----- Grid Search -----")

grid_search.fit(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print("The best cross-validation score:", grid_search.best_score_)
print("Test accuracy using the tuned model:", grid_search.score(X_test, y_test))
print("Best Train Accuracy:", grid_search.score(X_train, y_train))

# Metric          Baseline Model (max_depth=None)  Tuned Model (max_depth=3, min_samples_leaf=5)  What Changed
# Train Accuracy  1.0 (100%)                        0.721 (72.1%)                               No more memorization. The model stopped growing trees down to pure leaves.
# Test Accuracy   0.433 (43.3%)                     0.500 (50.0%)                               Improved generalization. Unseen test accuracy jumped by nearly 7 percentage points.
# Cross-Val Score —                                 0.592 (59.2%)                               Realistic expected performance across 5 folds.

print("----- Baseline with Best Params -----")

baseline_bestParam = RandomForestClassifier(
    random_state=42,
    max_depth=3,
    min_samples_leaf=5
)
baseline_bestParam.fit(X_train, y_train)
print("Baseline with Best Params Train Accuracy:", baseline_bestParam.score(X_train, y_train))
print("Baseline with Best Params Test Accuracy:", baseline_bestParam.score(X_test, y_test))
print("Baseline with Best Params Cross-Val Score:", cross_val_score(baseline_bestParam, X_train, y_train, cv=5, scoring="accuracy").mean())
