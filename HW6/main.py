import os
import urllib.request

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

DATA_FILE = "car_fuel_efficiency_2026.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/"
    "main/cohorts/2026/data/car_fuel_efficiency_2026.csv"
)

df = pd.read_csv(DATA_FILE)
df = df.fillna(0)

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(
    df_full_train, test_size=0.25, random_state=1
)

y_train = df_train.fuel_efficiency_mpg.values
y_val = df_val.fuel_efficiency_mpg.values

df_train = df_train.drop(columns=["fuel_efficiency_mpg"])
df_val = df_val.drop(columns=["fuel_efficiency_mpg"])

dv = DictVectorizer(sparse=True)
X_train = dv.fit_transform(df_train.to_dict(orient="records"))
X_val = dv.transform(df_val.to_dict(orient="records"))
features = list(dv.get_feature_names_out())

def rmse(y, y_pred):
    return np.sqrt(mean_squared_error(y, y_pred))

# ---------- Q1: which feature does a depth-1 tree split on? ----------
dt = DecisionTreeRegressor(max_depth=1)
dt.fit(X_train, y_train)
print("Q1")
print(export_text(dt, feature_names=features))

# ---------- Q2: random forest, 10 trees ----------
rf = RandomForestRegressor(n_estimators=10, random_state=1, n_jobs=-1)
rf.fit(X_train, y_train)
print("Q2 validation RMSE:", round(rmse(y_val, rf.predict(X_val)), 4))

# ---------- Q3: n_estimators ----------
print("Q3")
for n in [10, 50, 100, 150]:
    rf = RandomForestRegressor(n_estimators=n, random_state=1, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(f"  n_estimators={n}: RMSE={rmse(y_val, rf.predict(X_val)):.3f}")

# ---------- Q4: best max_depth by mean RMSE ----------
scores = []
for d in [10, 15, 20, 25]:
    for n in [10, 50, 100, 150]:
        rf = RandomForestRegressor(
            n_estimators=n, max_depth=d, random_state=1, n_jobs=-1
        )
        rf.fit(X_train, y_train)
        scores.append((d, n, rmse(y_val, rf.predict(X_val))))

df_scores = pd.DataFrame(scores, columns=["max_depth", "n_estimators", "rmse"])
print("Q4 mean RMSE per max_depth:")
print(df_scores.groupby("max_depth").rmse.mean().round(4))

# ---------- Q5: feature importance ----------
rf = RandomForestRegressor(
    n_estimators=10, max_depth=20, random_state=1, n_jobs=-1
)
rf.fit(X_train, y_train)
importances = pd.Series(rf.feature_importances_, index=features)
options = ["vehicle_weight", "horsepower", "acceleration", "engine_displacement"]
print("Q5 importances of the 4 options:")
print(importances[options].sort_values(ascending=False).round(4))

# ---------- Q6: XGBoost, eta 0.3 vs 0.1 ----------
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=features)
dval = xgb.DMatrix(X_val, label=y_val, feature_names=features)
watchlist = [(dtrain, "train"), (dval, "val")]

print("Q6")
for eta in [0.3, 0.1]:
    xgb_params = {
        "eta": eta,
        "max_depth": 6,
        "min_child_weight": 1,
        "objective": "reg:squarederror",
        "nthread": 8,
        "seed": 1,
        "verbosity": 1,
    }
    evals_result = {}
    model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=100,
        evals=watchlist,
        evals_result=evals_result,
        verbose_eval=False,
    )
    print(f"  eta={eta}: validation RMSE after 100 rounds = "
          f"{evals_result['val']['rmse'][-1]:.4f}")