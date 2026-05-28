# =========================================================
# ADABOOST REGRESSOR TRAINING SCRIPT
# =========================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import AdaBoostRegressor

from sklearn.metrics import (
    mean_squared_error,
    r2_score
)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("data/diabetes.csv")

print(df.head())

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df.drop("Outcome", axis=1)

y = df["Outcome"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# =========================================================
# HYPERPARAMETER TUNING
# =========================================================

param_grid = {

    'n_estimators': [50, 100, 200],

    'learning_rate': [0.01, 0.1, 1.0]

}

grid_search = GridSearchCV(

    AdaBoostRegressor(),

    param_grid,

    cv=5,

    scoring='r2'

)

grid_search.fit(
    X_train_scaled,
    y_train
)

best_model = grid_search.best_estimator_

print("Best Parameters:")

print(grid_search.best_params_)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = best_model.predict(
    X_test_scaled
)

# =========================================================
# EVALUATION
# =========================================================

mse = mean_squared_error(
    y_test,
    y_pred
)

r2 = r2_score(
    y_test,
    y_pred
)

print("Mean Squared Error:", mse)

print("R2 Score:", r2)

# =========================================================
# SAVE MODEL & SCALER
# =========================================================

joblib.dump(
    best_model,
    "models/adaboost_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Model Saved Successfully!")