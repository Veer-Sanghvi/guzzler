"""Vehicle fuel consumption modeling with physics-constrained LightGBM.

Public rebuild of the pipeline from my 2022 Corizo machine learning
internship, on the UCI Auto MPG dataset. Target is fuel consumption in
L/100 km. Three models are compared across 20 random splits: a linear
baseline, an unconstrained LightGBM, and a LightGBM with monotone
constraints that encode what physics already guarantees (heavier and
larger-displacement vehicles cannot consume less fuel).

Outputs: metrics.json + figures/.
"""
import json

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
RNG = 42
N_SPLITS = 20

# ---------------------------------------------------------------- load + clean
COLS = ["mpg", "cylinders", "displacement", "horsepower", "weight",
        "acceleration", "model_year", "origin", "car_name"]
df = pd.read_csv("data/auto-mpg.data", sep=r"\s+", names=COLS, na_values="?")
assert len(df) == 398 and df["car_name"].str.contains(" ").any(), \
    "parse check failed: expected 398 rows with intact multi-word car names"

# 6 rows have unknown horsepower; drop rather than impute on a 398-row set.
df = df.dropna(subset=["horsepower"]).reset_index(drop=True)

# Target: fuel consumption in L/100 km. 1 mile = 1.60934 km and 1 US gal =
# 3.78541 L, so L/100km = 100 * 3.78541 / (1.60934 * mpg) = 235.215 / mpg.
df["l_per_100km"] = 235.215 / df["mpg"]

FEATURES = ["cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin"]

# Physics the model is not allowed to contradict: consumption cannot fall
# when weight, displacement, horsepower, or cylinder count rises, and it
# should not rise for a newer model year (efficiency regulation era).
# Acceleration (0-60 time) and origin get no constraint.
MONOTONE = {"cylinders": 1, "displacement": 1, "horsepower": 1, "weight": 1,
            "acceleration": 0, "model_year": -1, "origin": 0}

LGB_PARAMS = dict(num_leaves=31, learning_rate=0.06, n_estimators=300,
                  min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                  random_state=RNG, verbose=-1)

def make_models():
    return {
        "linear_regression": LinearRegression(),
        "lightgbm": lgb.LGBMRegressor(**LGB_PARAMS),
        "lightgbm_monotone": lgb.LGBMRegressor(
            monotone_constraints=[MONOTONE[f] for f in FEATURES], **LGB_PARAMS),
    }

# --------------------------------------- evaluation across 20 random splits
X, y = df[FEATURES], df["l_per_100km"]
scores = {name: {"rmse": [], "mae": [], "r2": []} for name in make_models()}
for seed in range(N_SPLITS):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=seed)
    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        scores[name]["rmse"].append(float(np.sqrt(mean_squared_error(y_te, pred))))
        scores[name]["mae"].append(float(mean_absolute_error(y_te, pred)))
        scores[name]["r2"].append(float(r2_score(y_te, pred)))

summary = {
    name: {m: {"mean": float(np.mean(v)), "std": float(np.std(v))}
           for m, v in ms.items()}
    for name, ms in scores.items()
}
gbm_wins = int(sum(g < l for g, l in
                   zip(scores["lightgbm"]["rmse"],
                       scores["linear_regression"]["rmse"])))

# ------------------------- reference split for figures + residual analysis
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RNG)
idx_te = y_te.index
models = make_models()
preds = {}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    preds[name] = model.predict(X_te)

# worst misses of the constrained model, by actual car
resid = pd.DataFrame({
    "car": df.loc[idx_te, "car_name"],
    "actual": y_te.values,
    "predicted": preds["lightgbm_monotone"],
})
resid["error"] = resid["predicted"] - resid["actual"]
worst = resid.reindex(resid["error"].abs().sort_values(ascending=False).index)
worst_rows = worst.head(3)[["car", "actual", "predicted", "error"]]

results = {
    "n_samples": int(len(df)),
    "n_splits": N_SPLITS,
    "target": "l_per_100km",
    "lgb_params": LGB_PARAMS | {"note": "monotone model adds constraints"},
    "monotone_constraints": MONOTONE,
    "summary": summary,
    "lightgbm_beats_linear_on": f"{gbm_wins}/{N_SPLITS} splits",
    "worst_misses_monotone": worst_rows.round(2).to_dict("records"),
}
with open("metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results["summary"], indent=2))
print("gbm beats linear on", results["lightgbm_beats_linear_on"])
print(worst_rows.round(2).to_string(index=False))

# ------------------------------------------------------------------- figures
DARK = {"bg": "#0B0B0C", "surface": "#141415", "ink": "#FFFFFF",
        "muted": "#A3A3A6", "border": "#2A2A2D", "accent": "#C6F432",
        "link": "#6B6B70", "warn": "#d29922"}

def dark_ax(ax):
    ax.set_facecolor(DARK["bg"])
    for s in ax.spines.values():
        s.set_color(DARK["border"])
    ax.tick_params(colors=DARK["muted"])
    ax.xaxis.label.set_color(DARK["ink"])
    ax.yaxis.label.set_color(DARK["ink"])
    ax.title.set_color(DARK["ink"])

def dark_legend(ax):
    leg = ax.legend(facecolor=DARK["surface"], edgecolor=DARK["border"])
    for t in leg.get_texts():
        t.set_color(DARK["ink"])

# 1) physical response: consumption vs weight, all else held at median.
# The unconstrained model is free to wiggle non-physically; the constrained
# model is not. This is the figure the whole repo is about.
median_row = X_tr.median()
weights = np.linspace(X["weight"].min(), X["weight"].max(), 250)
sweep = pd.DataFrame([median_row] * len(weights))
sweep["weight"] = weights
fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=150, facecolor=DARK["bg"])
dark_ax(ax)
ax.plot(weights, models["lightgbm"].predict(sweep[FEATURES]),
        color=DARK["muted"], lw=2, ls="--", label="LightGBM, unconstrained")
ax.plot(weights, models["lightgbm_monotone"].predict(sweep[FEATURES]),
        color=DARK["accent"], lw=2.4, label="LightGBM, monotone in weight")
ax.set_xlabel("vehicle weight [lb]")
ax.set_ylabel("predicted consumption [L/100 km]")
ax.set_title("Model response to weight, other features at median")
dark_legend(ax)
fig.tight_layout()
fig.savefig("figures/response-to-weight.png", facecolor=DARK["bg"])

# 2) predicted vs actual, reference split
m = summary
fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150, facecolor=DARK["bg"])
dark_ax(ax)
lims = [y_te.min() - 0.5, y_te.max() + 0.5]
ax.plot(lims, lims, color=DARK["muted"], lw=1, ls="--", label="perfect prediction")
ax.scatter(y_te, preds["linear_regression"], s=26, color=DARK["link"], alpha=0.6,
           label="linear baseline")
ax.scatter(y_te, preds["lightgbm_monotone"], s=26, color=DARK["accent"], alpha=0.85,
           label="LightGBM, monotone")
ax.set_xlabel("actual consumption [L/100 km]")
ax.set_ylabel("predicted consumption [L/100 km]")
ax.set_title("Predicted vs actual, held-out split")
dark_legend(ax)
fig.tight_layout()
fig.savefig("figures/predicted-vs-actual.png", facecolor=DARK["bg"])

# 3) feature importance (gain), constrained model
imp = pd.Series(models["lightgbm_monotone"].booster_.feature_importance(
    importance_type="gain"), index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150, facecolor=DARK["bg"])
dark_ax(ax)
ax.barh(imp.index, imp.values, alpha=0.85,
        color=[DARK["muted"]] * (len(imp) - 1) + [DARK["accent"]])
ax.set_xlabel("total gain")
ax.set_title("Where the constrained model gets its signal")
fig.tight_layout()
fig.savefig("figures/feature-importance.png", facecolor=DARK["bg"])
print("figures written")
