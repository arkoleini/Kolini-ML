# Exported from ML-HyperParam-tune-optuna.ipynb.
# Install dependencies before running:
# python -m pip install seaborn pandas scikit-learn optuna matplotlib plotly

import seaborn as sns
import pandas as pd
healthexp = sns.load_dataset('healthexp')
print(healthexp.tail())

print(healthexp.head())

# Next, we need to convert our categorical data (Country) into a format that can used with machine learning models. We can do this with get_dummies in pandas.

healthexp = pd.get_dummies(healthexp)

y = healthexp['Life_Expectancy']
X = healthexp.drop(['Life_Expectancy'], axis=1)

# Now it’s time to split our data into X and Y dataframes. On the X side of things, drop the target which is Life Expectancy. Y set to Life Expectancy.bold text

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestRegressor
rfr = RandomForestRegressor(random_state=34)
print(rfr.fit(X_train, y_train))

y_pred = rfr.predict(X_test)

# Now that we fit the model and ran a prediction, let’s take a look at a few statistics. In particular mean absolute error, mean squared error, and the r2 score.

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print(mean_absolute_error(y_test, y_pred))

print(mean_squared_error(y_test, y_pred))

print(r2_score(y_test, y_pred))

# # Optuna Example
#
# The first thing we need to do is define an objective function. Inside the function create the hyperparameters you want to test.

from sklearn.model_selection import cross_val_score

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 100, 1000)
    max_depth = trial.suggest_int('max_depth', 10, 50)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 32)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 32)

    model = RandomForestRegressor(n_estimators=n_estimators,
                                  max_depth=max_depth,
                                  min_samples_split=min_samples_split,
                                  min_samples_leaf=min_samples_leaf)

    score = cross_val_score(model, X, y, n_jobs=-1, cv=5, scoring='neg_mean_squared_error').mean()
    return score

# Install Optuna before running: python -m pip install optuna

# Then we create a study. I’m going to use seed=42.
import optuna
from sklearn.model_selection import cross_val_score
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.RandomSampler(seed=42)) # Default is random Search

# Optimize your study, send in the parameters of objective and the amount of trials.
study.optimize(objective, n_trials=100)

# Next grab the best hyper parameters and values.
best_params = study.best_params
print(f"Best Hyperparameters: {best_params}")

best_params = study.best_params
print(f"Best Hyperparameters: {best_params}")

best_score = study.best_value
print(f"Best Accuracy: {best_score:.3f}")

# # Visualizationn

import matplotlib.pyplot as plt

optuna.visualization.plot_optimization_history(study).show()

optuna.visualization.plot_parallel_coordinate(study).show()

optuna.visualization.plot_slice(study, params=['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']).show()

optuna.visualization.plot_param_importances(study).show()

# ## Lets grab each hyperparameter from the dictionary.

best_n_estimators = best_params['n_estimators']
best_max_depth = best_params['max_depth']
best_min_samples_split = best_params['min_samples_split']
best_min_samples_leaf = best_params['min_samples_leaf']

# Then lets rebuild our random forest regressor with the parameters from optuna.

best_model = RandomForestRegressor(n_estimators=best_n_estimators,
max_depth=best_max_depth,
min_samples_split=best_min_samples_split,
min_samples_leaf=best_min_samples_leaf)
print(best_model.fit(X_train, y_train))

y_pred = best_model.predict(X_test)

# Let’s compare the results to what we had earlier

print(mean_absolute_error(y_test, y_pred))

print(mean_absolute_error(y_test, y_pred))

print(r2_score(y_test, y_pred))
