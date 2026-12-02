<p align="center">
  <img src="assets/readme/banner.png" alt="Section view of an inline-four engine and gearbox with drawing-style callouts for the model's seven input features, and a title block reading guzzler, drawn by V. Sanghvi" width="100%">
</p>

<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/wordmark-dark.png"><img src="assets/readme/wordmark-light.png" alt="guzzler" height="56"></picture></h1>

**A fuel consumption model that is not allowed to contradict the machine.** LightGBM with monotone constraints, predicting L/100 km from engine and vehicle configuration on the public UCI Auto MPG dataset.

[![ci](https://github.com/Veer-Sanghvi/guzzler/actions/workflows/ci.yml/badge.svg)](https://github.com/Veer-Sanghvi/guzzler/actions/workflows/ci.yml)
![python 3.12](https://img.shields.io/badge/python-3.12-0B0B0C?labelColor=2A2A2D&color=C6F432)
![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-0B0B0C?labelColor=2A2A2D&color=C6F432)
[![license MIT](https://img.shields.io/badge/license-MIT-0B0B0C?labelColor=2A2A2D&color=C6F432)](LICENSE)

| Model | RMSE [L/100 km] | MAE [L/100 km] | R² |
|---|---|---|---|
| Linear regression (baseline) | 1.38 ± 0.12 | 1.04 | 0.88 |
| LightGBM, unconstrained | 1.25 ± 0.13 | 0.92 | 0.90 |
| **LightGBM, monotone** | **1.33 ± 0.12** | **0.99** | **0.89** |

Mean ± standard deviation over 20 random 80/20 splits of 392 cars, from the committed [`metrics.json`](metrics.json). The constrained model gives up about 0.07 L/100 km of RMSE, roughly 6 percent, to gain a guarantee the unconstrained one cannot make: its response to weight, displacement, horsepower and cylinder count never goes the wrong way.

## The machine first

Fuel consumption is a statement about energy. Every kilometre, the engine has to supply the work lost to rolling resistance, which scales with vehicle mass, plus the kinetic energy of every acceleration, which also scales with mass, plus the pumping and friction losses of turning the engine itself, which grow with how much air it swallows per revolution, which is displacement. Hold everything else fixed and add mass or displacement, and the fuel burned cannot go down. The same reasoning fixes the sign for horsepower and cylinder count, and the regulation era behind the model year fixes the sign the other way: a newer car of the same configuration should not burn more.

That is not a hypothesis the data gets to vote on. It is a constraint the model has to satisfy.

## What a tree model does without it

A gradient-boosted tree model is a pile of step functions. Between training points it will happily predict that a 4,300 lb sedan burns less fuel than a 4,000 lb one, because nothing in the loss function says it cannot. Sweep weight with every other feature held at its median and the unconstrained model does exactly that:

![Model response to weight, other features at median: the unconstrained model wiggles, the monotone model only rises](figures/response-to-weight.png)

LightGBM accepts monotone constraints, so the constrained model is required to never decrease consumption with weight, displacement, horsepower, or cylinder count, and never increase it for a newer model year. The lime curve is that model. The constraint vector, straight from `fuel_consumption.py`:

| feature | unit | constraint | meaning |
|---|---|---|---|
| `cylinders` | count | +1 | consumption never falls as cylinders rise |
| `displacement` | in³ | +1 | never falls with displacement |
| `horsepower` | hp | +1 | never falls with power |
| `weight` | lb | +1 | never falls with mass |
| `acceleration` | s, 0 to 60 mph | 0 | free |
| `model_year` | 19xx | −1 | never rises for a newer year |
| `origin` | 1 US, 2 Europe, 3 Japan | 0 | free |

The banner at the top shows the training-median configuration of the reference split (4 cylinders, 151 in³, 95 hp, 2855 lb, 15.5 s, model year 76, US) and the constrained model's prediction for it, 9.95 L/100 km. Both numbers come from [`assets/readme/scene/median_row.py`](assets/readme/scene/median_row.py), which reuses the script's exact cleaning, split and parameters.

## Results

LightGBM beats the linear baseline on 18 of 20 splits, so the edge is consistent in direction, but the mean gap of about 0.1 L/100 km is small next to the split-to-split noise. One split proves nothing here, which is why the table reports 20.

<p align="center">
  <img src="figures/predicted-vs-actual.png" alt="Predicted vs actual consumption on the held-out split, linear baseline and monotone LightGBM" width="49%">
  <img src="figures/feature-importance.png" alt="Feature importance by total gain for the constrained model" width="49%">
</p>

### The worst miss is a rotary engine

The largest residual on the reference split is the Mazda RX-3, under-predicted by 4 L/100 km. That is not random error. The RX-3 has a Wankel rotary engine, and its listed displacement does not mean what displacement means for a piston engine; rotaries burn far more fuel than their displacement suggests. The model's biggest failure has a mechanical explanation, and finding it is the part of the job that metrics alone never do.

## Quick start

```
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python fuel_consumption.py
```

Writes `metrics.json` and the three figures. Exact numbers shift slightly with platform and library version; the table above comes from the committed `metrics.json`. Dataset: [UCI Machine Learning Repository, Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) (Quinlan, 1993), included in `data/`.

The README banner is a three.js section view rendered headlessly; `assets/readme/scene/render.sh` regenerates it from the scene source in that folder.

## How it works

One script, [`fuel_consumption.py`](fuel_consumption.py), end to end:

1. **Load and clean.** 398 rows; the 6 with unknown horsepower are dropped rather than imputed, because on a 398-row set an imputation model is more machinery than the missingness deserves. 392 remain.
2. **Target in L/100 km, not mpg.** Consumption is the physical quantity of interest and its errors read directly (1 mile = 1.60934 km, 1 US gal = 3.78541 L, so L/100 km = 235.215 / mpg).
3. **Three models, same features.** A linear baseline, an unconstrained LightGBM, and the same LightGBM with the constraint vector above. A booster that cannot beat least squares is decoration, so the baseline comes first.
4. **20 random 80/20 splits.** RMSE, MAE and R² on held-out data, reported as mean ± standard deviation. Regression metrics, because consumption is continuous.
5. **Small-data discipline.** 313 training rows overfit default tree settings, so the configuration leans on few leaves, a low learning rate, and strong subsampling, held fixed across all splits.
6. **No engineered ratio features.** Power-to-weight and displacement-per-cylinder were tried and contributed nothing; trees already split on the raw components. They were removed rather than kept for show.
7. **A reference split for the figures and the residual table**, so the worst misses can be named by car.

## Limitations, stated plainly

- **Provenance.** This is a public rebuild of the pipeline I built during my 2022 machine learning internship at Corizo, where I worked with LightGBM on a vehicle fuel consumption dataset and a supply chain dataset. That code and data are not mine to publish, so this repo reimplements the approach end to end on the public UCI Auto MPG dataset. Yes, Auto MPG is a famous beginner dataset. It was chosen on purpose: it is public, auditable, and about a machine.
- **The data is model years 1970 to 1982.** The constraints hold for the physics; the fitted values hold for that fleet, not for a modern one.
- **The constraint is a guarantee of direction, not of magnitude.** The monotone model cannot say a heavier car burns less, but it can still be wrong about how much more.
- **Configuration features only.** No driving cycle, no aerodynamics, no tyre data. The rotary-engine miss shows what a configuration-only model structurally cannot see.
- **The accuracy edge over least squares is small and noisy.** 18 of 20 splits, about 0.1 L/100 km. The table reports the spread so the reader can weigh it.
- **CI checks style and that the script parses.** The committed `metrics.json` and figures are the artifacts; CI does not retrain.

## Related research

Each line says what the paper covers and where it touches guzzler. None of them claims guzzler extends it.

1. [Friedman (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics.](https://doi.org/10.1214/aos/1013203451) The founding paper on gradient boosting, the method family LightGBM implements.
2. [Chen and Guestrin (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD Conference.](https://doi.org/10.1145/2939672.2939785) The closest peer-reviewed sibling of LightGBM with a DOI; it supports the same monotone-constraint option guzzler relies on.
3. [Cano et al. (2019). Monotonic classification: An overview on algorithms, performance measures and data sets. Neurocomputing.](https://doi.org/10.1016/j.neucom.2019.02.024) Surveys learning under monotonicity constraints, the idea behind the rule that a heavier car cannot be predicted to burn less fuel.
4. [Estaji et al. (2020). Evaluation of Different Machine Learning Tools in End-to-End Prediction of Vehicle Fuel Consumption in California. International Conference on Transportation and Development 2020 (ASCE).](https://doi.org/10.1061/9780784483138.007) Compares machine learning models for vehicle fuel consumption, the same prediction target on a different dataset.

## Cite

GitHub reads [`CITATION.cff`](CITATION.cff); the "Cite this repository" button in the sidebar gives APA and BibTeX.

```
Sanghvi, V. (2026). guzzler: physics-constrained LightGBM for vehicle fuel consumption (Version 1.0.0) [Computer software]. https://github.com/Veer-Sanghvi/guzzler
```

---

Veer Sanghvi · Mechanical Engineering, Wentworth Institute of Technology · [portfolio](https://veer-sanghvi.github.io/) · companion repo: [restock](https://github.com/Veer-Sanghvi/restock) · [MIT license](LICENSE)
