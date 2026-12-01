import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# STEP 1 — Create a sample music dataset (runs independently).
rng = np.random.default_rng(42)
n = 120
# generates n random numbers from a uniform distribution between 0.1 and 1.0.
energy = rng.uniform(0.1, 1.0, n)
loudness = rng.normal(-8, 3, n)
tempo = rng.normal(120, 18, n)
liveness = rng.uniform(0.05, 0.8, n)

# Genre is the target; other columns will be input features.
genre = np.where(energy + (loudness + 12) / 20 > 0.9, "Rock", "Pop")
music_df = pd.DataFrame({
    "genre": genre,
    "popularity": rng.integers(30, 100, n),
    "loudness": loudness,
    "liveness": liveness,
    "tempo": tempo,
    "energy": energy,
    "danceability": rng.uniform(0.1, 1.0, n),
})
# Add missing values to FEATURES so imputation has work to do.
music_df.loc[[1, 8, 19, 33, 67, 92], "energy"] = np.nan
music_df.loc[[3, 14, 28, 51, 85], "danceability"] = np.nan


print (f"genre: {genre[:10]}")
print ("#######################################")
print (f"music_df: {music_df.head(10)}")


# STEP 2 — Clean only essential columns (same idea as the slide).
# Missing energy/danceability values are kept for the imputer.
music_df = music_df.dropna(
    subset=["genre", "popularity", "loudness", "liveness", "tempo"]
)
# Convert Rock to 1, and other genres to 0 (binary target).
music_df["genre"] = np.where(music_df["genre"] == "Rock", 1, 0)
# X = features; y = classification target (Rock or not Rock).
X = music_df.drop("genre", axis=1).values
y = music_df["genre"].values



# STEP 3 — Split FIRST to keep test data independent.
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.3, random_state=42, stratify=y)


# STEP 4 — Define the ordered pipeline.
# Imputation: fill missing numeric features with TRAINING column means.
# Logistic regression: learn to predict whether genre is Rock.
steps = [
    ("imputation", SimpleImputer(strategy="mean")),
    ("logistic_regression", LogisticRegression(max_iter=1000)),
]
pipeline = Pipeline(steps)


# STEP 5 — fit() automatically runs imputer.fit_transform(X_train),
# then trains LogisticRegression using the cleaned X_train.
pipeline.fit(X_train, y_train)


# STEP 6 — At prediction time the pipeline only TRANSFORMS test X,
# then predicts classes. It does NOT refit the imputer on test data.
y_pred = pipeline.predict(X_test)
accuracy = pipeline.score(X_test, y_test)


# STEP 7 — Display useful results for learning.
print("Train/test rows:", len(X_train), "/", len(X_test))
print("Missing cells in training BEFORE:", np.isnan(X_train).sum())
print("Missing cells in test BEFORE:    ", np.isnan(X_test).sum())
# Inspect the same trained imputer inside the pipeline.
trained_imputer = pipeline.named_steps["imputation"]
print("Training feature means:", np.round(trained_imputer.statistics_, 3))
# Demo only: inspect the clean arrays, without refitting anything.
X_train_clean = trained_imputer.transform(X_train)
X_test_clean = trained_imputer.transform(X_test)
print("Missing cells in training AFTER: ", np.isnan(X_train_clean).sum())
print("Missing cells in test AFTER:     ", np.isnan(X_test_clean).sum())
print("Test accuracy:", round(accuracy, 3))
print("First 5 predictions:", y_pred[:5])  # 1 = Rock, 0 = not Rock
print("First 5 true labels:", y_test[:5])
