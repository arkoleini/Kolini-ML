"""
### Challenge 5: Inspecting What Trees Learned (Feature Importance vs. Permutation Importance)

#### The Scenario:
Now that you have tuned your **Random Forest** from Challenge 4 (`best_rf` with `max_depth=3`, `min_samples_leaf=5`, `n_estimators=50`), your marketing team brings a critical business question:

> *"Which customer features actually drive coupon redemption, and which ones are just noise?"*

Random Forest gives you two distinct ways to answer this:
1. **Default MDI (Mean Decrease in Impurity / Gini Importance):** `model.feature_importances_`.  
   * It measures how much each feature decreases tree node impurity across all splits in the forest.
   * *The Catch:* It is computed strictly on the training data, and it is known to falsely inflate the importance of high-cardinality or continuous numerical features—even when they are pure noise!
2. **Permutation Feature Importance (`permutation_importance`):**  
   * It evaluates on the **unseen holdout test set (`X_test, y_test`)**.
   * It randomly shuffles the values of a single column while keeping all other columns untouched, then measures how much the model's test score drops.
   * If shuffling `income_k` ruins your accuracy, `income_k` is genuinely informative. But if shuffling `age` doesn't hurt accuracy at all (or the score drop is near `0.0` or even negative), that feature has no predictive power on unseen data!

---

### Your Coding Task

Building directly on your script from Challenge 4:

#### 1. Extract and Print Default Gini Importance
Using your tuned model `best_rf = grid_search.best_estimator_` (or `baseline_bestParam`):
```python
best_rf = grid_search.best_estimator_

print("--- Default Gini Feature Importances (MDI) ---")
for name, imp in zip(X_train.columns, best_rf.feature_importances_):
  print(f"{name}: {imp:.4f}")
```

#### 2. Compute and Print Permutation Importance on `X_test`
```python
from sklearn.inspection import permutation_importance

# Run permutation importance on the holdout test set
perm_importance = permutation_importance(
    best_rf, X_test, y_test, n_repeats=10, random_state=42
)

print("\n--- Permutation Feature Importances (on X_test) ---")
for name, mean_score, std_score in zip(
    X_test.columns,
    perm_importance.importances_mean,
    perm_importance.importances_std,
):
  print(f"{name}: {mean_score:.4f} +/- {std_score:.4f}")
```

#### 3. Diagnostic Questions:
* Did any feature get a non-zero Gini importance score on the training set?
* What happened to those same features under Permutation Importance on the test set?
* If a feature's permutation importance score is `0.0000` or negative (e.g. `-0.0167`), what does that tell the marketing team about using that feature in production?


"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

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

print("------------------ Grid Search --------------------")

grid_search.fit(X_train, y_train)


best_rf = grid_search.best_estimator_

print("--------------- Default Gini Feature Importances (MDI) ---------")
for name, imp in zip(X_train.columns, best_rf.feature_importances_):
  print(f"{name}: {imp:.4f}")



# Run permutation importance on the holdout test set
perm_importance = permutation_importance( best_rf, X_test, y_test, n_repeats=10, random_state=42)

print("\n------------ Permutation Feature Importances (on X_test)-------------")
for name, mean_score, std_score in zip(
    X_test.columns,
    perm_importance.importances_mean,
    perm_importance.importances_std,
):print(f"{name}: {mean_score:.4f} +/- {std_score:.4f}")
