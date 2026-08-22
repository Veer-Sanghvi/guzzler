# Vehicle Fuel Consumption Prediction

LightGBM regression on the UCI Auto MPG dataset, predicting fuel consumption in L/100 km from vehicle configuration, against a linear baseline it has to beat to earn its complexity.

**Provenance, stated plainly:** this is a public rebuild of the pipeline I built during my 2022 machine learning internship at Corizo, where I worked on a vehicle fuel consumption dataset and a supply chain dataset with LightGBM. The original internship code and data are not mine to publish, so this repo reimplements the same approach end to end on the public UCI Auto MPG dataset (392 usable rows after cleaning).

## Results

| Model | RMSE [L/100 km] | MAE [L/100 km] | R² |
|---|---|---|---|
| Linear regression (baseline) | 1.24 | 0.95 | 0.89 |
| LightGBM (tuned) | 1.19 | 0.89 | 0.90 |

![Predicted vs actual](figures/predicted-vs-actual.png)

![Feature importance](figures/feature-importance.png)

## Decisions, and why

- **Target is L/100 km, not mpg.** Consumption is what the resume line and the real question are about; mpg is its reciprocal, and modeling the quantity you actually care about keeps the error metric in meaningful units (an RMSE of 1.19 L/100 km reads directly).
- **Regression metrics, not classification.** Fuel consumption is a continuous quantity, so the honest scoreboard is RMSE, MAE, and R² on a held-out test set, not accuracy or F1.
- **A linear baseline first.** A gradient booster that cannot beat ordinary least squares is decoration. Here LightGBM wins, but only by about 4 percent RMSE, which leads to the honest finding below.
- **Engineered features an engineer would reach for**: power-to-weight ratio and displacement per cylinder, computed before any model sees the data. The importance plot shows raw displacement, horsepower, and weight still carry most of the signal on this dataset.
- **Small-data tuning discipline.** With 313 training rows, default tree settings overfit, so the grid searched few leaves, low learning rates, and strong subsampling under 5-fold cross-validation.
- **Dropped 6 rows with unknown horsepower** rather than imputing; on a 398-row dataset an imputation model is more machinery than the missingness deserves.

## The honest finding

On small, clean, tabular data, a tuned LightGBM model beats linear regression by only a few percent. That is not a failure of the tool; it is the well-known regime where gradient boosting earns its keep on larger and messier data than this. Knowing when the simple model is enough is the transferable lesson, and it is the same judgment call as choosing a hand calculation over FEA when the load case is clean.

## Run it

```
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python fuel_consumption.py
```

Outputs `metrics.json` and the two figures. Dataset: [UCI Machine Learning Repository, Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) (Quinlan, 1993), included in `data/`.

---

Veer Sanghvi · Mechanical Engineering, Wentworth Institute of Technology · [portfolio](https://veer-sanghvi.github.io/)
