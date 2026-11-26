# guzzler

Physics-constrained LightGBM for vehicle fuel consumption.

A model of a machine, not a leaderboard entry. This repo predicts vehicle fuel consumption in L/100 km from configuration (weight, displacement, horsepower, cylinders, model year) and treats the physics as a requirement: the model is not allowed to say a heavier car burns less fuel.

**Provenance, stated plainly.** This is a public rebuild of the pipeline I built during my 2022 machine learning internship at Corizo, where I worked with LightGBM on a vehicle fuel consumption dataset and a supply chain dataset. That code and data are not mine to publish, so this repo reimplements the approach end to end on the public UCI Auto MPG dataset. Yes, Auto MPG is a famous beginner dataset. It was chosen on purpose: it is public, auditable, and about a machine. What separates this from the tutorial version is everything below.

## The physics is a constraint, not a hope

A gradient-boosted tree model is a pile of step functions. Between training points it will happily predict that a 4,300 lb sedan burns less fuel than a 4,000 lb one, because nothing in the loss function says it cannot. Sweep weight with every other feature held at its median and the unconstrained model does exactly that:

![Model response to weight](figures/response-to-weight.png)

The fix is not more data or a deeper model. LightGBM accepts monotone constraints, so the constrained model is required to never decrease consumption with weight, displacement, horsepower, or cylinder count, and never increase it for a newer model year. The green curve is that model. The physics guarantee costs about 0.07 L/100 km of RMSE, roughly 6 percent. That trade is the whole point: a slightly less accurate model that cannot contradict physics is worth more in an engineering setting than a slightly sharper one that can.

## Results

Evaluated across 20 random 80/20 splits, mean ± standard deviation:

| Model | RMSE [L/100 km] | MAE [L/100 km] | R² |
|---|---|---|---|
| Linear regression (baseline) | 1.38 ± 0.12 | 1.04 | 0.88 |
| LightGBM, unconstrained | 1.25 ± 0.13 | 0.92 | 0.90 |
| LightGBM, monotone | 1.33 ± 0.12 | 0.99 | 0.89 |

LightGBM beats the linear baseline on 18 of 20 splits, so the edge is consistent in direction, but the mean gap of about 0.1 L/100 km is small next to the split-to-split noise. One split proves nothing here, which is why the table reports 20.

![Predicted vs actual](figures/predicted-vs-actual.png)

![Feature importance](figures/feature-importance.png)

## The worst miss is a rotary engine

The largest residual on the reference split is the Mazda RX-3, under-predicted by 4 L/100 km. That is not random error. The RX-3 has a Wankel rotary engine, and its listed displacement does not mean what displacement means for a piston engine; rotaries burn far more fuel than their displacement suggests. The model's biggest failure has a mechanical explanation, and finding it is the part of the job that metrics alone never do.

## Decisions, and why

- **Target is L/100 km, not mpg.** Consumption is the physical quantity of interest and its errors read directly (1 mile = 1.60934 km, 1 US gal = 3.78541 L, so L/100 km = 235.215 / mpg).
- **Regression metrics, not classification.** Consumption is continuous; the honest scoreboard is RMSE, MAE, and R² on held-out data.
- **A linear baseline first.** A booster that cannot beat least squares is decoration. It does beat it here, and the margin is reported honestly, noise and all.
- **No engineered ratio features.** Power-to-weight and displacement-per-cylinder were tried and contributed nothing; trees already split on the raw components. They were removed rather than kept for show.
- **Small-data discipline.** 313 training rows overfit default tree settings, so the configuration leans on few leaves, a low learning rate, and strong subsampling, held fixed across all splits.
- **Dropped 6 rows with unknown horsepower** rather than imputing; on 398 rows an imputation model is more machinery than the missingness deserves.

## Run it

```
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python fuel_consumption.py
```

Writes `metrics.json` and the three figures. Exact numbers shift slightly with platform and library version; the table above comes from the committed `metrics.json`. Dataset: [UCI Machine Learning Repository, Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) (Quinlan, 1993), included in `data/`.

## Related research

Each line says what the paper covers and where it touches guzzler. None of them claims guzzler extends it.

1. [Friedman (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics.](https://doi.org/10.1214/aos/1013203451) The founding paper on gradient boosting, the method family LightGBM implements.
2. [Chen and Guestrin (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD Conference.](https://doi.org/10.1145/2939672.2939785) The closest peer-reviewed sibling of LightGBM with a DOI; it supports the same monotone-constraint option guzzler relies on.
3. [Cano et al. (2019). Monotonic classification: An overview on algorithms, performance measures and data sets. Neurocomputing.](https://doi.org/10.1016/j.neucom.2019.02.024) Surveys learning under monotonicity constraints, the idea behind the rule that a heavier car cannot be predicted to burn less fuel.
4. [Estaji et al. (2020). Evaluation of Different Machine Learning Tools in End-to-End Prediction of Vehicle Fuel Consumption in California. International Conference on Transportation and Development 2020 (ASCE).](https://doi.org/10.1061/9780784483138.007) Compares machine learning models for vehicle fuel consumption, the same prediction target on a different dataset.

To cite this repository, GitHub reads [`CITATION.cff`](CITATION.cff).

---

Veer Sanghvi · Mechanical Engineering, Wentworth Institute of Technology · [portfolio](https://veer-sanghvi.github.io/) · companion repo: [restock](https://github.com/Veer-Sanghvi/restock)
