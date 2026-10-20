# News return models

Six models: ridge and SVR on each of the two feature sets, LightGBM, and an ordinary linear regression on sentiment plus volatility. Exact results are saved in `reports/comparison.csv`:

| Model | Features | Reserved holdout Sharpe |
| --- | --- | ---: |
| `sentiment_ridge` | Good, bad, neutral plus realized volatility: 4 features | 3.320 |
| `magnitude_ridge` | Sentiment, signed magnitudes, and volatility: 13 features | 3.217 |
| `lightgbm` | Same 13 features as magnitude ridge | 2.794 |
| `sentiment_svr` | Same 4 features as sentiment ridge | 3.069 |
| `magnitude_svr` | Same 13 features as magnitude ridge | 3.005 |
| `sentiment_linear` | Ordinary linear regression on sentiment plus volatility: 4 features | 3.320 |

Each model predicts the market-adjusted return from the close of bar 49 to the close of bar 59. All six use fixed template classification and news available through bar 49. All six models also use realized volatility from close prices through bar 49. No company identities, sectors, or learned company relationships enter these six models. The earlier company experiment remains in `company_features.py` and `train_company_models.py`, separate from this final comparison.

## Use the model now

The default `predictions.csv` is the sentiment-plus-volatility ridge submission. Separate files are `predictions_sentiment_ridge.csv`, `predictions_magnitude_ridge.csv`, `predictions_lightgbm.csv`, `predictions_sentiment_svr.csv`, `predictions_magnitude_svr.csv`, and `predictions_sentiment_linear.csv`. Each has 10,000 rows with the official `headline_id,pred` columns. Submission values are expressed in **basis points** (raw model return × 10,000), so 0.001 becomes 10. This common positive scaling preserves the challenge Sharpe. Unscaled copies are `predictions_<model>_returns.csv`; the model API and backtests return fractional returns. Nothing has been uploaded to Arcade.

Run from this directory with the project environment:

```python
from data import sessions
from model import my_prediction, load_model

# Challenge-compatible single-session callback, sentiment + volatility ridge:
prediction = my_prediction(sessions.get_oos_data().iloc[0])

# Other models and efficient batch prediction:
model = load_model("magnitude_ridge")  # or "lightgbm", "sentiment_svr", "magnitude_svr", "sentiment_linear"
predictions = model.predict(sessions.get_oos_data())
```

All submission models are saved in `artifacts/<model>.joblib`. Keep the Python source files beside the artifacts when loading them. `algoarena.ipynb` contains the exploration and model workflow.

## Reproduce training and evaluation

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_data.py
.venv/bin/python train_models.py
# To train only the new SVRs:
.venv/bin/python train_models.py --models sentiment_svr magnitude_svr
# To retrain the magnitude + volatility models:
.venv/bin/python train_models.py --models magnitude_ridge lightgbm magnitude_svr
# To train ordinary linear regression on sentiment + volatility:
.venv/bin/python train_models.py --models sentiment_linear
.venv/bin/python backtest.py --model sentiment_ridge
.venv/bin/python cross_validate.py --model sentiment_ridge
.venv/bin/python -m pytest -q
```

The installed environment already has the dependencies, including LightGBM. The exact versions used are in `reports/environment.json`.

The first 8,000 sessions (IDs 1000–8999) are development data. Both ridge models use the same fixed alpha, **0.0001**, as requested. Five shuffled folds with seed 42 estimate ridge performance and select LightGBM and SVR hyperparameters by mean validation Sharpe. Sessions 9000–10999 form the reserved 2,000-session holdout. Classification/time weights are fixed and scalers are fitted within each fold. After evaluation, each submission model is refitted on all 10,000 labelled sessions.

Saved evaluation inputs and results:

- `data/backtest/development.parquet`, `holdout.parquet`: pre-decision news, bars 0–49 close prices, and provided target returns. All models use those prices to compute volatility.
- `data/backtest/cv_folds.csv`, `split_manifest.json`: exact reproducible splits.
- `data/backtest/*_<model>_features.parquet`: feature matrices plus target returns.
- `reports/<model>_cv_predictions.csv`: 8,000 out-of-fold predictions with fold IDs.
- `reports/<model>_holdout_predictions.csv`: 2,000 independent holdout predictions.
- `artifacts/validation/<model>.joblib`: fitted on development only, for valid repeat backtests.
- `reports/<model>_cv_results.csv`, `<model>_metrics.json`, and `comparison.csv`: hyperparameter scores and metrics.

`algoarena.ipynb` also calls the official `sessions.run_ins_backtest` for each development-only checkpoint and saves all official statistics in `reports/official_ins_backtests.csv`. This official function scores all 10,000 in-sample rows, including fitted development rows; its combined score is descriptive. The 2,000-session holdout result remains the independent estimate.

`backtest.py` loads the development-only checkpoint. Do not evaluate a final submission checkpoint on the holdout: it was subsequently trained on those labels. OOF predictions use parameters selected on the same folds, so they are not nested CV estimates. The holdout is the independent estimate; hidden OOS performance is unknown.

## Features

The sentiment ridge, SVR, and ordinary linear regression use four features: remaining good, bad, and neutral news, plus realized volatility. The 50 observed event types map to 15 good, 15 bad, and 20 neutral types. No sentiment classifier is trained. Office openings and joint ventures are neutral in this synthetic taxonomy.

Volatility is the sample standard deviation (`ddof=1`) of the 49 simple close-to-close returns, `close[t] / close[t-1] - 1`, within bars 0–49. It stays in per-bar fractional-return units without annualization. All models require all 50 finite positive close prices at training and prediction time; later prices and target returns are ignored. Ridge, SVR, and ordinary linear regression standardize this feature within each training fold alongside the news features. LightGBM uses the observed volatility directly. This is an additional regression input; predictions remain fractional returns.

Each count is weighted by the remaining fraction of a 10-bar drift after bar 49: `clip((headline_bar - 39.5) / 10, 0, 1)`. A bar-40 headline has weight 0.05; a bar-49 headline has weight 0.95. Earlier headlines contribute zero. This incorporates the supplied half-bar first/last response hypothesis.

Magnitude ridge, magnitude SVR, and LightGBM each use four channels per sentiment: count, signed unitless amount, signed percentage points, signed USD millions. A loss of 40 becomes `amount=-40`; an addition of 40 becomes `amount=40`; a 12% loss becomes `percent_points=-12`; a $40M loss becomes `usd_millions=-40`. Dollar units are normalized (`$1.2B` → `1200` USD millions), and amounts/percentages stay separate. Realized volatility is appended as the thirteenth input. Ridge standardizes each channel inside each training fold.

`reports/event_response_research.csv` checks the supplied drift hypothesis on development-session bar 1–49 returns only, using overlapping 10-bar event kernels. It never uses future bars or holdout labels. The six models use the category labels, not this research regression's fitted event coefficients. `reports/model_comparison.png` shows the independent holdout comparison.

## Support vector regression

`sentiment_svr` reuses the exact four sentiment-plus-volatility features from `sentiment_ridge`. `magnitude_svr` reuses the exact 13 features from `magnitude_ridge`. Both use an RBF kernel with `gamma="scale"`, the same C candidates (0.1, 1.0), and the same epsilon candidates (0.05, 0.15). Epsilon is measured in standard deviations of the training targets.

Feature standardization and target standardization are fitted inside each CV training fold. Scaling the tiny fractional returns makes epsilon meaningful; `TransformedTargetRegressor` converts predictions back to fractional-return units before scoring or export. The existing five folds and 2,000-session holdout are reused. Both ridge alphas remain fixed at 0.0001.

SVR artifacts, separate submissions, feature matrices, CV predictions, holdout predictions, and official notebook backtests follow the same names as the existing models. `reports/<model>_details.json` records the kernel, C, epsilon, target scale, and number of support vectors.

`reports/before_magnitude_volatility/` preserves the preceding magnitude-model scores and saved predictions for comparison.

## Ordinary linear regression

`sentiment_linear` uses ordinary least squares with an intercept and no regularization. It uses the same four sentiment-plus-volatility inputs, training-fold feature scaling, five development folds, and 2,000-session holdout as `sentiment_ridge`. It has no alpha parameter. Its holdout Sharpe is 3.320, effectively identical to ridge with the very small alpha of 0.0001.

Use `load_model("sentiment_linear")` for fractional-return predictions. The fitted models are saved under `artifacts/` and `artifacts/validation/`; submission predictions are in `predictions_sentiment_linear.csv`, with unscaled returns in `predictions_sentiment_linear_returns.csv`. Coefficients, feature matrices, cross-validation results, and holdout results follow the same naming convention as the ridge models.

## Comparison with hrt-algo-arena

Run `.venv/bin/python compare_hrt_models.py` to compare all six project models with `hrt-algo-arena/model.py:FinalModel` and `hrt-algo-arena/improved_model.py:JointDriftModel`. The datasets are byte-identical. HRT models are fitted from scratch on sessions 1000–8999 with their default parameters, and all models are scored on sessions 9000–10999. During HRT fitting, data access is restricted to training sessions. Prediction inputs contain only bars 0–49 and exclude target returns.

On this common 2,000-session holdout, sentiment linear regression scores **3.320 Sharpe**, HRT FinalModel scores **3.775**, and HRT JointDriftModel scores **3.893**. This compares complete strategies: HRT also uses sector relevance, residual price features, risk-based sizing, and the full 100-bar training paths to estimate news responses. It is not a comparison with identical features. This existing holdout has already been viewed during development.

`reports/hrt_comparison/` contains all eight models' scores, paired bootstrap intervals, aligned predictions, a comparison plot, fitted HRT coefficients, and a manifest with exact split IDs and source/data hashes. HRT source snapshots are preserved under `sources/`. PnL curves use unit average absolute position so differing raw position scales are comparable.
