"""
Challenge 2: Classification, Imbalanced Data & Decision Thresholds
Let's level up to Classification.
Scenario:
You are building a Customer Churn Predictor (whether a customer will cancel their subscription: 1 for Churn, 0 for Stay).
In subscription businesses, churn is typically imbalanced (e.g., ~15% churn rate, 85% stay).
The business team tells you: "Missing a customer who is about to
churn costs us $500 in lost lifetime value. Annoying a loyal customer 
with a retention discount email only costs us $10."

1- Splits into X_train, X_test, y_train, y_test (use stratify=y to preserve the 15% churn ratio in both splits!).
2- Sets up a ColumnTransformer (StandardScaler for numeric, OneHotEncoder for contract_type).
3- Builds a Pipeline using LogisticRegression and fits it on X_train, y_train.
Take a shot at writing Step 1 for this classification challenge!
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

np.random.seed(42)
n_samples = 200

df = pd.DataFrame({
    "monthly_charges": np.random.uniform(20, 120, n_samples),
    "tenure_months": np.random.randint(1, 72, n_samples),
    "contract_type": np.random.choice(["Month-to-Month", "One-Year", "Two-Year"], n_samples),
    # 85% stay (0), 15% churn (1) -> Imbalanced!
    "churn": np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
})

X_train, X_test, y_train, y_test = train_test_split(
    df.drop("churn", axis=1),
    df["churn"],
    test_size=0.15,
    random_state=42,
    stratify=df["churn"]
)

print ("=======================================Step 1 =============================================")
print("X_train shape:", X_train.shape)
print("y_train distribution:\n", y_train.value_counts(normalize=True))
print("X_test shape:", X_test.shape)
print("y_test distribution:\n", y_test.value_counts(normalize=True))


numeric_features = ["monthly_charges", "tenure_months"]
categorical_features = ["contract_type"]

preprocessor = ColumnTransformer(
    transformers=[
      ('numeric', StandardScaler(),  numeric_features),
      ('categorical',OneHotEncoder() , categorical_features)
    ]
)

model_pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("modelprocess", LogisticRegression())
    ]
)

model_pipeline.fit(X_train,y_train) 

"""
Your Task: Step 2

    **Outstanding job!** Your Step 1 code is virtually flawless:

1. **`stratify=df["churn"]`**: This was crucial. By stratifying, both your training and test sets maintain the exact ~15% churn / 85% stay distribution.
2. **`ColumnTransformer`**: Clean separation of `StandardScaler` on numerical features (`monthly_charges`, `tenure_months`) and `OneHotEncoder` on `contract_type`.
3. **`Pipeline`**: Encapsulating the preprocessing and `LogisticRegression()` to completely prevent data leakage.

---

### Step 2: Evaluation on Imbalanced Data (The "Accuracy Trap")

Now let's see why raw accuracy can be so deceptive on imbalanced datasets, and why the confusion matrix and precision/recall matter so much.

Remember the business scenario:
* **Missing a churner (False Negative):** Costs **500** in lost customer lifetime value.
* **Falsely flagging a loyal customer (False Positive):** Costs only **$10** (a discount email).



### Your Task: Step 2

Write the code to evaluate your fitted `model_pipeline` on `X_test`:

1. **Generate default predictions:**
2. **Compute and print:**
   * **Accuracy:** using `accuracy_score(y_test, y_pred)`
   * **Confusion Matrix:** using `confusion_matrix(y_test, y_pred)`
   * **Classification Report:** using `classification_report(y_test, y_pred)`
3. **Analyze the Results (Diagnostic Questions):**
   * What was your model's **Accuracy**?
   * How many actual churners (`churn = 1`) were in your test set, and how many did the default model successfully catch (**True Positives**)?
   * Looking at the business cost ($500 per missed churner vs. $10 per false alarm), is the default threshold of 0.5 helping or hurting the business?

Run your script, inspect the outputs, and paste your code and findings!
"""
print ("=======================================Step2=============================================")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model_pipeline.predict(X_test)

Accuracy = accuracy_score(y_test , y_pred)
print (f"Accuracy: {Accuracy}")

Confusion = confusion_matrix(y_test , y_pred)
print (f"Confusion: {Confusion}")

Classification = classification_report(y_test , y_pred, zero_division=0)
print (f"Classification: {Classification}")

print ("=======================================Step3=============================================")
"""
Step 3: Fixing the Problem with Decision Threshold Tuning
Instead of accepting the default binary predict() (which uses a fixed cutoff of $0.5$), we can 
use predict_proba() to extract the raw predicted probability of churn. 

If someone has even a 20% (0.20) chance of churning, it makes total financial sense to spend 
$10 on an email to try and save a $500 customer!
"""

# Extract predicted probabilities for the positive class (churn = 1):
# predict_proba returns probabilities for [class 0, class 1]
y_probs = model_pipeline.predict_proba(X_test)[:, 1]

# Apply a lower custom threshold (e.g., 0.20 or 0.15):
custom_threshold = 0.20
y_pred_tuned = (y_probs >= custom_threshold).astype(int) # 1 if probability >= threshold, else 0]

confusion_tuned = confusion_matrix(y_test , y_pred_tuned)
print (f"Confusion (Tuned): {confusion_tuned}")

print ("=======================================Step4=============================================")

"""
### Step 4: Visualizing the Entire Spectrum with the ROC Curve & ROC-AUC

Instead of guessing whether the threshold should be `0.50`, `0.20`, or `0.10`, data scientists use the **ROC Curve (Receiver Operating Characteristic)** and **ROC-AUC (Area Under the Curve)** to evaluate performance across **all possible thresholds at once**.

* **X-axis:** False Positive Rate (\\(\text{FPR} = \frac{FP}{FP + TN}\\)) — *The false alarm rate.*
* **Y-axis:** True Positive Rate (\\(\text{TPR} = \text{Recall} = \frac{TP}{TP + FN}\\)) — *The detection rate.*
* **ROC-AUC Score:**
  * **`1.0`:** Perfect classifier (catches all churners with zero false alarms).
  * **`0.5`:** Random guessing (a diagonal coin-toss line).
  * **`< 0.5`:** Worse than random guessing.

---

### Your Task: Step 4

Write the code to:
1. Import `roc_curve` and `roc_auc_score` from `sklearn.metrics`.
2. Compute the ROC-AUC score using `roc_auc_score(y_test, y_probs)`.
3. Compute the curve coordinates:
4. Print the **ROC-AUC score** and take a look at the first few values of `thresholds`, `fpr`, and `tpr`.

Run it on your script and paste what you get!
"""

from sklearn.metrics import roc_auc_score, roc_curve
roc_auc = roc_auc_score(y_test, y_probs)    
fpr, tpr, thresholds = roc_curve(y_test, y_probs)

print(f"ROC-AUC Score: {roc_auc}")
print(f"Thresholds: {thresholds[:5]}")
print(f"FPR: {fpr[:5]}")
print(f"TPR: {tpr[:5]}")
    