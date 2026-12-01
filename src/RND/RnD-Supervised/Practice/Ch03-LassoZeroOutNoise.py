"""
    Your Coding Task: Seeing Lasso Zero Out Noise
    Write a Python script to see Lasso eliminate noise features:
    1. Setup the Synthetic Dataset:    Create a dataset where only x1 actually drives the target y, while x2, x3, x4, and x5 are pure random noise:
    
    2. Preprocess: Standardize X using StandardScaler() (regularization penalties depend heavily on feature scale!).
    3. Train and Compare: Fit an unregularized LinearRegression() on the scaled features and print its coefficients.
    Fit a Lasso(alpha=0.5) model on the scaled features and print its coefficients.
    4. Diagnostic Question: What happened to the coefficients of x2_noise, x3_noise, x4_noise, and x5_noise when switching from LinearRegression to Lasso?
"""


import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n = 100

# x1 is the true signal
x1 = np.random.uniform(1, 10, n)

# x2 to x5 are completely irrelevant noise features
x2 = np.random.normal(0, 1, n)
x3 = np.random.normal(5, 2, n)
x4 = np.random.uniform(20, 50, n)
x5 = np.random.normal(10, 3, n)

# Target y depends ONLY on x1 (with a bit of random gaussian noise)
y = 5 * x1 + np.random.normal(0, 1, n)

X = pd.DataFrame({
    "x1_signal": x1,
    "x2_noise": x2,
    "x3_noise": x3,
    "x4_noise": x4,
    "x5_noise": x5
})

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lin_reg = LinearRegression()
lin_reg.fit(X_scaled, y)
print("Linear Regression Coefficients:", lin_reg.coef_)

lasso = Lasso(alpha=0.5)
lasso.fit(X_scaled, y)
print("Lasso Coefficients:", lasso.coef_)

# LinearRegression Coefficients: [13.409, 0.052, -0.168, 0.115, 0.103]
# Even though features 2 through 5 were completely random noise, Ordinary Least Squares still assigned small, non-zero weights to every single one of them. In a real project with hundreds of columns, this leads directly to overfitting.
# Lasso Coefficients (alpha=0.5): [12.902, -0.0, -0.0, 0.0, 0.0]
# Lasso used its $L_1$ penalty (sum of absolute weights) to drive the coefficients of all four noise features to exact zeros.
# It kept only x1_signal, while slightly shrinking its weight from 13.41 to 12.90 to control model variance.