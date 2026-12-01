
  #  "cell_type": "markdown",
  #  "id": "9d010f1c",
  #  "metadata": {},
  #  "source": [
  #   "# Challenge 1: The E-Commerce Sales Prediction (Regression)\n",
  #   "### Scenario:\n",
  #   "You are working as a data scientist for an online retail company. The marketing team wants to predict total_spend (continuous target variable in dollars) using customer engagement features:\n",
  #   "session_duration (minutes spent on the site)\n",
  #   "pages_visited (number of pages viewed)\n",
  #   "membership_years (years the user has been a member)\n",
  #   "discount_used (categorical: \"Yes\" or \"No\")\n",
  #   "You have a pandas DataFrame called df with these columns, and total_spend is the target column y."
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error


df = pd.DataFrame({
    "session_duration": np.random.randint(1, 60, 100),
    "pages_visited": np.random.randint(1, 20, 100),
    "membership_years": np.random.randint(1, 10, 100),
    "discount_used": np.random.choice(["Yes", "No"], 100),
    "total_spend": np.random.randint(10, 500, 100)
})
  
print(f"DataFrame head:\n{df.head()}")
X= df.drop("total_spend", axis=1)
y = df["total_spend"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric_features", StandardScaler(), ["session_duration", "pages_visited", "membership_years"]),
        ("cat", OneHotEncoder(drop='first'), ["discount_used"])
    ]
)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

#check R2 score
r2_scorre = r2_score(y_test, y_pred)
print(f"R2 score: {r2_scorre}")
rmse = root_mean_squared_error(y_test, y_pred)
print(f"RMSE: {rmse}")

cross_val_scores = cross_val_score(model_pipeline, X_train, y_train, cv=6, scoring='r2')
print(f"Cross-validation R2 scores: {cross_val_scores}")
print(f"Mean cross-validation R2 score: {cross_val_scores.mean()}") 
print(f"Standard deviation of R² scores: {cross_val_scores.std()}")