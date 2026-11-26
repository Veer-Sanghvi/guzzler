"""Print the numbers the banner shows: the training-median row of the
reference split and the monotone model's prediction for it. Same data
cleaning, features, split and parameters as fuel_consumption.py.
Run from the repo root: ./.venv/bin/python assets/readme/scene/median_row.py
"""
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import train_test_split

COLS = ["mpg", "cylinders", "displacement", "horsepower", "weight",
        "acceleration", "model_year", "origin", "car_name"]
df = pd.read_csv("data/auto-mpg.data", sep=r"\s+", names=COLS, na_values="?")
df = df.dropna(subset=["horsepower"]).reset_index(drop=True)
df["l_per_100km"] = 235.215 / df["mpg"]
FEATURES = ["cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin"]
MONOTONE = {"cylinders": 1, "displacement": 1, "horsepower": 1, "weight": 1,
            "acceleration": 0, "model_year": -1, "origin": 0}
LGB_PARAMS = dict(num_leaves=31, learning_rate=0.06, n_estimators=300,
                  min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, verbose=-1)
X_tr, _, y_tr, _ = train_test_split(df[FEATURES], df["l_per_100km"],
                                    test_size=0.2, random_state=42)
model = lgb.LGBMRegressor(
    monotone_constraints=[MONOTONE[f] for f in FEATURES], **LGB_PARAMS).fit(X_tr, y_tr)
median = X_tr.median()
print(median.to_dict())
print("monotone prediction, L/100 km:",
      round(float(model.predict(pd.DataFrame([median])[FEATURES])[0]), 2))
assert model.predict(pd.DataFrame([median])[FEATURES])[0] > 0
