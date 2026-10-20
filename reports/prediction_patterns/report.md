# Prediction patterns and trained model

The original `predictions.csv` contains 10,000 valid forecasts, IDs 11000–20999, and no realized labels. It exactly matches the existing sentiment ridge output. Forecast magnitudes are basis-point position units, as documented by the original trainer. It is not valid to train on those predictions as if they were true returns.

## Patterns in the original submission

- 39.73% of predictions are positive; the median is -2.294 and the mean is 0.017. Sign imbalance alone does not prove miscalibration.
- 1,427 sessions have no headlines during bars 40–49. Only 1.12% have positive predictions, and their average forecast is -2.904. This is a behavior to investigate, not proof those predictions are wrong.
- Good-news weight correlates 0.756 with forecasts; bad-news weight correlates -0.653. Volatility correlation is 0.075.
- Prediction lag-1 correlation is 0.00008, and session-ID correlation is 0.0160. The checked lags show little linear ordering structure. Synthetic sessions are separate examples; session IDs and forecast lags are excluded from model inputs.
- Average absolute position is similar across volatility quintiles (see `submission_groups.csv`). This motivates testing explicit variance-based sizing.

## Model ideas and training

Compare the existing four-feature sentiment regression, the same regression with inverse-variance sizing, and sector drift models with either core features or additional price features. Core features are learned sector-relevant remaining news response, price level after subtracting estimated news response, and three-bar residual momentum. Additional features cover residual one-/ten-bar momentum, close location, and the last opening gap. Sector membership is inferred from company suffixes and the dominant sector among visible companies; it is a proxy rather than a supplied label. News effects assume a ten-bar linear response with a half-bar onset. These rules reuse the existing `sector_drift_model` package.

There are 20 predeclared specifications: two sentiment baselines and 18 sector variants (two feature sets × three ridge alphas × three risk penalties). Effect shrinkage stays fixed at 5. Each fold fits its own event-response coefficients from visible training prices, its own target regression/scaler, and its own position normalization. Hyperparameters are ranked by mean validation-fold challenge Sharpe. Fold assignment follows the existing five saved folds across 8,000 development sessions. This prevents validation data from entering learned preprocessing, following [scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

Cross-fitted development-feature correlations with realized returns (exploratory marginal relationships; not causal effects):

| Feature | Target correlation |
| --- | ---: |
| news_score | 0.2238 |
| residual_level | -0.0384 |
| residual_momentum_3 | 0.0273 |
| residual_momentum_1 | 0.0129 |
| residual_momentum_10 | 0.0103 |
| close_vs_mid | 0.0365 |
| last_gap | -0.0085 |
| close_vol | 0.0137 |
| risk_vol | 0.0141 |

Leading development results:

| Specification | Mean fold Sharpe | Fold standard deviation |
| --- | ---: | ---: |
| sector_core_alpha1_risk0.1 | 3.448 | 0.299 |
| sector_core_alpha10_risk0.1 | 3.448 | 0.299 |
| sector_core_alpha100_risk0.1 | 3.447 | 0.298 |
| sector_price_alpha100_risk0.1 | 3.414 | 0.301 |
| sector_price_alpha10_risk0.1 | 3.413 | 0.302 |
| sector_price_alpha1_risk0.1 | 3.413 | 0.302 |
| sector_core_alpha1_risk0 | 3.332 | 0.241 |
| sector_core_alpha10_risk0 | 3.332 | 0.241 |

The selected specification is **`sector_core_alpha1_risk0.1`**, locked before this run's holdout evaluation. Selection-fold scores are optimistic due to model selection and are not nested-CV estimates.

## Evaluation on the existing 2,000-session holdout

| Model | Sharpe | Position/return correlation | Expected-return MSE | Direction accuracy |
| --- | ---: | ---: | ---: | ---: |
| Sentiment baseline | 3.320 | 0.227 | 0.00008279 | 57.05% |
| Selected model | 3.896 | 0.246 | 0.00008159 | 57.85% |

Sharpe difference: +0.577; paired-session bootstrap 95% interval [0.198, 0.980] using 3,000 resamples. Intervals condition on fitted models and omit uncertainty from training, searching, and earlier holdout reuse. The challenge uses sqrt(252) times session-profit mean divided by session-profit standard deviation. Profits equal position × provided return. Return MSE uses separate expected-return forecasts rather than positions.

**This holdout has already been examined in earlier repo experiments.** It is excluded from fitting and selection in this run, but it is not a new untouched test set. The hidden 10,000-session OOS returns are unavailable. This run makes no claim about a leaderboard score or live-market performance.

![Forecast patterns and evaluation](analysis.png)

## Saved model and use

`artifacts/prediction_patterns/validation.joblib` trains on IDs 1000–8999 only. `artifacts/prediction_patterns/final.joblib` refits the locked specification on all 10,000 labeled sessions for submission. `predictions_pattern_model.csv` contains 10,000 official-format `headline_id,pred` rows in relative position units; training fixes one normalization so fitted training positions have mean absolute size 1. This positive scale preserves Sharpe. `predictions_pattern_model_returns.csv` contains fractional expected returns. The original `predictions.csv`, model defaults, and existing checkpoints remain unchanged. No submission was uploaded.

```python
import joblib
from sector_drift_model.data import load_sessions

model = joblib.load('artifacts/prediction_patterns/final.joblib')
inputs = load_sessions(oos=True)
positions = model.predict(inputs)
expected_returns = model.expected_returns(inputs)
single_position = model.predict_row(inputs.iloc[0])
```

Reproduce from the repo root with `.venv/bin/python train_prediction_patterns.py`. Full candidate scores, OOF positions, cross-fitted features, holdout predictions, bootstrap intervals, source/data hashes, and dependency versions are alongside this report. Validation checks are in `tests/test_prediction_patterns.py`.
