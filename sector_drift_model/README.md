# Sector drift model

A separate model based on the headline-drift ideas in `../hrt-algo-arena/model.py`,
`improved_model.py`, and `research_model.py`. Existing models and outputs are
left in their original folders. All outputs from this experiment live here.

## Run

From `/Users/mike/algoarean`, using the existing environment:

```bash
# Fit effects and return regressions inside five development folds, select
# a configuration, save a development-only checkpoint, and score the holdout.
.venv/bin/python -m sector_drift_model.backtest train

# Reproduce the holdout from that checkpoint, without training or selecting.
.venv/bin/python -m sector_drift_model.backtest evaluate

# Validate the new model and saved predictions.
.venv/bin/python -m pytest -q sector_drift_model/test_model.py
```

Dependencies are already installed. For a new environment use
`pip install -r sector_drift_model/requirements.txt`. Data defaults to `../data`;
`--data-dir` can point to `../hrt-algo-arena`, which contains the same challenge
parquets. Split assignments always come from `../data/backtest`.

```python
from sector_drift_model import load_model, my_prediction
from sector_drift_model.data import load_sessions

model = load_model()  # development-only validation checkpoint
sessions = load_sessions(oos=True)
positions = model.predict(sessions)
expected_returns = model.expected_returns(sessions)  # fractional-return forecasts
one_position = my_prediction(sessions.iloc[0])
```

## Ideas carried over and changes

1. Infer the main sector from the number of **distinct companies** in the
   observed headlines. Equal sector counts split relevance evenly; off-sector
   news has zero weight. The five fixed sector suffix groups come from the
   reference model, rather than being rediscovered from the test data.
2. Pool company names, numeric amounts, and wording variants into 50 event
   families. This experiment does not model headline magnitudes.
3. Fit all overlapping event responses **jointly**, instead of averaging
   post-headline returns separately. The response is a fixed ten-bar ramp with
   half of the first bar's contribution. A bar-49 event has 95% of its effect
   remaining; a bar-40 event has 5% remaining. A common bar intercept and ridge
   shrinkage keep market drift and overlapping news from contaminating effects.
4. Estimate these effects from training sessions' **bars 0–49 only**. Neither
   second-half prices nor target labels enter this first stage. Its effects are
   in units of observed close-to-close log-return volatility.
5. Subtract the implied news path from observed prices. The selected return
   regression uses remaining news drift, residual price level, and residual
   three-bar momentum, plus an intercept. An expanded seven-feature alternative
   was tested only on development folds and was not selected.
6. Fit a weighted ridge regression to the provided market-adjusted return from
   close 49 to close 59. Use the mean of close-to-close and Garman–Klass
   volatility as observed risk. The final relative position is
   `mu / (risk_vol**2 * (1 + K * z**2))`, where `z = mu / close_vol`.

`predict()` returns **relative position sizes**. They are not return forecasts
or basis points. `expected_returns()` returns fractional-return forecasts. A
positive common position scaling preserves the challenge Sharpe. Position
normalization in the report uses only development out-of-fold predictions.

## Evaluation and results

The existing 8,000 development sessions (IDs 1000–8999), five shuffled folds
(seed 42), and 2,000 holdout sessions (IDs 9000–10999) are reused. Event effects,
feature scales, and regression coefficients are refitted inside every fold.
The first-stage fit sees no validation-session prices. Predictions always
discard news and OHLC bars after 49 before feature computation or sector inference.

Twelve candidates were recorded before fitting: two feature sets, ridge alpha
in `{1, 10, 100}`, and risk penalty `K` in `{0, 0.1}`. Event shrinkage is fixed
at 5 and response timing is fixed at a half bar. The selected configuration is
`core`, `alpha=1`, `K=0.1`; it is refitted on development only before holdout
evaluation.

| Model / evaluation | Challenge Sharpe |
| --- | ---: |
| New model, selected-parameter development OOF | 3.446 |
| **New model, 2,000-session holdout** | **3.896** |
| Original HRT `model.py:FinalModel`, same holdout | 3.775 |
| HRT pooled research variant, same holdout | 3.871 |
| Existing sentiment ridge, same holdout | 3.320 |
| Existing magnitude ridge, same holdout | 3.217 |
| Existing LightGBM, same holdout | 2.794 |

The new holdout directional accuracy is **57.85%**. Its gross return per unit
absolute exposure is **29.99 bps**, and its session-bootstrap 95% interval for
gross Sharpe is **[3.258, 4.503]**. Illustrative round-trip costs of 5 bps per
unit absolute exposure reduce Sharpe to **3.285**; 10 bps reduce it to **2.656**.
These are sensitivity calculations, without a market-impact or financing model.

Sharpe follows the challenge's `sqrt(252) * mean(PnL) / std(PnL, ddof=1)`
convention. Sessions are independent synthetic examples, not a dated trading
history. Cumulative plots follow session-ID order; they are not compounded
portfolio returns. The OOF score was used for selection and is not nested CV.
The holdout did not enter this model's fit or selection, but was already used
in earlier workspace experiments. It is therefore **not a fresh lockbox**.
Bootstrap intervals assume independent sessions and exclude selection uncertainty.
Hidden OOS performance remains unknown. The original HRT `FinalModel` was
refitted on the same 8,000 development sessions and scored on the same holdout.
The new model's Sharpe improvement over it is 0.121 (3.22%), with a paired
session-bootstrap 95% difference interval of [-0.007, 0.248]. This interval
includes zero, so the small improvement is not conclusive. The saved HRT
pooled research variant scores 3.871; its difference from the new model is
only 0.025, with a paired 95% interval of [-0.067, 0.115]. Other existing-model
scores come from their saved holdout predictions. Exact comparison inputs,
source hashes, and results are in `reports/hrt_comparison.json` and
`reports/hrt_original_holdout_predictions.csv`.

## Saved files

- `artifacts/validation.joblib`: development-only checkpoint used by `evaluate`
  and the default callback. The fitted training session IDs are stored in it.
- `reports/search_space.json`, `protocol.json`, `cv_folds.csv`: fixed search
  space, session assignments, and evaluation protocol.
- `reports/cv_results.csv`, `development_oof_predictions.csv`: all candidate
  CV scores and the selected configuration's out-of-fold predictions.
- `reports/holdout_predictions.csv`: targets, relative positions, expected
  returns, positions normalized by development exposure, and gross PnL.
- `reports/metrics.json`, `comparison.csv`, `cost_sensitivity.csv`: scores,
  uncertainty estimates, comparable saved baselines, and cost sensitivity.
- `reports/model_details.json`, `environment.json`: learned event effects,
  regression coefficients, selected configuration, and library versions.
- `reports/backtest.png`: performance and diagnostic charts.

Optional OOS export, after evaluating:

```bash
.venv/bin/python -m sector_drift_model.backtest export
```

This fits a separate `artifacts/final.joblib` on all 10,000 labelled sessions
and writes `predictions.csv` (`headline_id,pred`, relative positions) plus
`expected_returns.csv` (fractional-return forecasts). The validation checkpoint
is preserved. Use `load_model(validation=False)` only for OOS prediction after
this command; it has seen the holdout labels. No submission is uploaded.
