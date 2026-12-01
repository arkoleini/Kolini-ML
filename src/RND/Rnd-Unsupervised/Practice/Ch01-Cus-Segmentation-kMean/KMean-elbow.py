"""
Challenge 6: Customer Segmentation with K-Means & The Elbow Method

The Scenario
You are working as a data scientist for a fintech platform. The marketing team wants to segment 300 active users based on their financial behavior so they can design tailored credit card offers:
annual_income_k: Annual income in thousands of dollars (e.g., $20k to $120k).
spending_score: An internal score from 1 to 100 based on transaction frequency and amount.

The team doesn't know in advance how many natural customer segments exist. Your job is to find the right number of clusters ($k$) using K-Means Clustering and evaluate them mathematically using Inertia (the Elbow Method) and the Silhouette Score.

Critical Rule for K-Means: Feature Scaling
Because K-Means uses Euclidean distance to assign data points to cluster centroids, 
features with larger numeric scales (e.g., annual_income_k in tens of thousands) will completely dominate 
features with smaller scales (e.g., scores or ratios). StandardScaler is mandatory before running K-Means!

"""

# Create the synthetic customer dataset:
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# Generate synthetic customer clusters
income = np.r_[
    np.random.normal(25, 5, 100),
    np.random.normal(70, 8, 100),
    np.random.normal(100, 10, 100),
]
spending = np.r_[
    np.random.normal(80, 7, 100),
    np.random.normal(50, 6, 100),
    np.random.normal(20, 5, 100),
]

df = pd.DataFrame(
    {"annual_income_k": income, "spending_score": spending}
).clip(lower=1)

"""
  2. **Standardize the features:**  
    Scale `df` using `StandardScaler` to produce `X_scaled`.

  3. **Compute Inertia for \\(k = 1\\) to \\(k = 8\\):**  
    Run a loop testing `n_clusters` from 1 to 8:
    * Fit `KMeans(n_clusters=k, random_state=42, n_init=10)` on `X_scaled`.
    * Record each model's **inertia** (`model.inertia_`, which represents the within-cluster sum of squared distances).

  4. **Print or inspect the inertia values:**  
    Print each \\(k\\) alongside its inertia value.
"""

#   Scale `df` using `StandardScaler` to produce `X_scaled`.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

inertias = []

for k in range(1, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

# Positive drops show how much adding one cluster reduces inertia.
inertia_drops = -np.diff(inertias)

print(f"{'k':>2} {'Inertia':>12} {'Drop from previous k':>22}")
for k, inertia in enumerate(inertias, start=1):
    drop = "N/A" if k == 1 else f"{inertia_drops[k - 2]:.2f}"
    print(f"{k:>2} {inertia:>12.2f} {drop:>22}")

# Note: Silhouette score requires at least 2 clusters!
silhouette_scores = []
for k in range(2, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    y_predicted = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, y_predicted)
    silhouette_scores.append(score)

print(f"{'k':>2} {'Silhouette Score':>18}")
for k, score in enumerate(silhouette_scores, start=2):
    print(f"{k:>2} {score:>18.4f}")


# What This Tells You
# The Inertia Elbow: At $k=3$, the rate of inertia drop suddenly flattens from 113.81 down to just 6.87.
# The Silhouette Peak: The Silhouette Score peaks at 0.7396 at $k=3$. A score above 0.7 indicates strong, distinct cluster separation with tight cohesion.
# What happens after $k=3$: As $k$ increases from 4 to 8, the silhouette score plummets from 0.7396 down to 0.3702. This confirms that adding clusters beyond 3 is simply splitting real natural groups into artificial sub-clusters.


#----------------------Step3------------------------------
# Step 3: Extracting Business Personas (Profiling the Clusters)
# Now that math has confirmed $k = 3$ is the optimal choice, the marketing team needs you to answer the business question:
# "Who are these 3 customer segments, and how should we target them?"
# To profile clusters, we:
# 1. Fit the final model with n_clusters=3.
# 2. Attach the predicted cluster labels back onto the original, unscaled DataFrame (df['cluster'] = labels).
# 3. Compute the mean of each feature grouped by cluster.

# Fit the final model with n_clusters=3
final_model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = final_model.fit_predict(X_scaled)

# 2. Inspect cluster sizes
print("--- Customer Counts per Cluster ---")
print(df["cluster"].value_counts())

# 3. Profile each cluster using unscaled feature averages
cluster_profiles = df.groupby("cluster").mean()
print("\n--- Cluster Feature Means (Unscaled) ---")
print(cluster_profiles)

"""
  interpreting:
  
  1. Customer Counts per Cluster

  Cluster 2: 101 customers
  Cluster 1: 100 customers
  Cluster 0:  99 customers
  * **Clean, Balanced Segments:** The clusters are split almost evenly at ~100 customers each (~33% of the customer base).
  * This confirms that K-Means discovered natural, dense groupings without creating tiny outlier groups or disproportionate clusters.

  2. Segment Profiling &amp; Business Personas

By examining the average unscaled metrics (`annual_income_k` vs. `spending_score`), we can define distinct marketing personas:

| Cluster | Avg. Annual Income      | Avg. Spending Score   | Marketing Persona                                       | Financial Profile &amp; Behavior                                                        |
| ------- | ----------------------- | --------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **0**   | **$101.0k** *(High)*    | **19.4** *(Low)*      | **"The Cautious Affluent"** (Wealth Builders / Savers)  | High earning potential, but very disciplined or frugal with discretionary spending. |
| **1**   | **$24.5k** *(Low)*      | **80.7** *(High)*     | **"The Aspirational Spenders"** (Enthusiastic Shoppers) | Lower income, but highly active transaction volume and high propensity to spend.    |
| **2**   | **$70.2k** *(Moderate)* | **49.4** *(Moderate)* | **"The Balanced Mainstream"** (Steady Middle Market)    | Solid middle-tier income with balanced, predictable spending habits.                |

"""