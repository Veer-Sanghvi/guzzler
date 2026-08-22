"""Vehicle fuel consumption prediction with LightGBM.

Public rebuild of the pipeline from my 2022 Corizo machine learning
internship, on the UCI Auto MPG dataset. Target is fuel consumption in
L/100 km (converted from mpg), evaluated with regression metrics against
a linear baseline. Outputs: metrics.json + figures/.
"""
import json

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

matplotlib.use("Agg")
RNG = 42

# ---------------------------------------------------------------- load + clean
COLS = ["mpg", "cylinders", "displacement", "horsepower", "weight",
        "acceleration", "model_year", "origin", "car_name"]
df = pd.read_csv("data/auto-mpg.data", sep=r"\s+", names=COLS, na_values="?")

# 6 rows have unknown horsepower; drop rather than impute on a 398-row set.
df = df.dropna(subset=["horsepower"]).reset_index(drop=True)

# target: fuel consumption in L/100 km (what the pump actually charges you for)
df["l_per_100km"] = 235.215 / df["mpg"]

# ------------------------------------------------------------- feature eng.
# ratios a mechanical engineer would reach for before any model does
df["power_to_weight"] = df["horsepower"] / df["weight"]          # hp per lb
df["displacement_per_cyl"] = df["displacement"] / df["cylinders"]

FEATURES = ["cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin",
            "power_to_weight", "displacement_per_cyl"]
X = df[FEATURES]
y = df["l_per_100km"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RNG)

def evaluate(name, model, X_te, y_te):
    pred = model.predict(X_te)
    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
    }, pred

# ------------------------------------------------------------------ baseline
lin = LinearRegression().fit(X_train, y_train)
lin_metrics, lin_pred = evaluate("linear_regression", lin, X_test, y_test)

# ------------------------------------------------------------------ lightgbm
# small grid; 313 training rows will overfit a default-sized tree model,
# so the grid leans on few leaves, shallow depth, and strong subsampling.
grid = {
    "num_leaves": [7, 15, 31],
    "learning_rate": [0.03, 0.06],
    "n_estimators": [300, 600],
    "min_child_samples": [10, 20],
}
search = GridSearchCV(
    lgb.LGBMRegressor(random_state=RNG, subsample=0.8, colsample_bytree=0.8,
                      verbose=-1),
    grid, cv=KFold(5, shuffle=True, random_state=RNG),
    scoring="neg_root_mean_squared_error", n_jobs=-1)
search.fit(X_train, y_train)
gbm = search.best_estimator_
gbm_metrics, gbm_pred = evaluate("lightgbm", gbm, X_test, y_test)

results = {
    "n_samples": int(len(df)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "target": "l_per_100km",
    "best_params": search.best_params_,
    "cv_rmse": float(-search.best_score_),
    "test": [lin_metrics, gbm_metrics],
}
with open("metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))

# ------------------------------------------------------------------- figures
DARK = {"bg": "#0d1117", "surface": "#161b22", "ink": "#c9d1d9",
        "muted": "#8b949e", "accent": "#39d353", "link": "#58a6ff"}

def dark_ax(ax):
    ax.set_facecolor(DARK["bg"])
    for s in ax.spines.values():
        s.set_color(DARK["muted"])
    ax.tick_params(colors=DARK["muted"])
    ax.xaxis.label.set_color(DARK["ink"])
    ax.yaxis.label.set_color(DARK["ink"])
    ax.title.set_color(DARK["ink"])

# predicted vs actual
fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150, facecolor=DARK["bg"])
dark_ax(ax)
lims = [y_test.min() - 0.5, y_test.max() + 0.5]
ax.plot(lims, lims, color=DARK["muted"], lw=1, ls="--", label="perfect prediction")
ax.scatter(y_test, lin_pred, s=26, color=DARK["link"], alpha=0.65,
           label=f"linear (RMSE {lin_metrics['rmse']:.2f})")
ax.scatter(y_test, gbm_pred, s=26, color=DARK["accent"], alpha=0.85,
           label=f"LightGBM (RMSE {gbm_metrics['rmse']:.2f})")
ax.set_xlabel("actual consumption [L/100 km]")
ax.set_ylabel("predicted consumption [L/100 km]")
ax.set_title("Predicted vs actual, held-out test set")
leg = ax.legend(facecolor=DARK["surface"], edgecolor=DARK["muted"])
for t in leg.get_texts():
    t.set_color(DARK["ink"])
fig.tight_layout()
fig.savefig("figures/predicted-vs-actual.png", facecolor=DARK["bg"])

# feature importance (gain)
imp = pd.Series(gbm.booster_.feature_importance(importance_type="gain"),
                index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150, facecolor=DARK["bg"])
dark_ax(ax)
ax.barh(imp.index, imp.values, color=DARK["accent"], alpha=0.85)
ax.set_xlabel("total gain")
ax.set_title("LightGBM feature importance")
fig.tight_layout()
fig.savefig("figures/feature-importance.png", facecolor=DARK["bg"])
print("figures written")
