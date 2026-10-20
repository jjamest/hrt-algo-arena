# Shared-holdout comparison with hrt-algo-arena

Every model is trained on sessions 1000–8999 and evaluated on sessions 9000–10999 (2,000 sessions). HRT defaults are fixed; fitting is restricted to training-session data. Prediction inputs stop at bar 49 and exclude target returns.

| Model | Holdout Sharpe | Bootstrap 95% interval | Correlation |
| --- | ---: | ---: | ---: |
| sentiment_ridge | 3.320 | [2.700, 3.940] | 0.227 |
| magnitude_ridge | 3.217 | [2.602, 3.841] | 0.220 |
| lightgbm | 2.794 | [2.173, 3.409] | 0.196 |
| sentiment_svr | 3.069 | [2.464, 3.665] | 0.217 |
| magnitude_svr | 3.005 | [2.376, 3.635] | 0.211 |
| sentiment_linear | 3.320 | [2.700, 3.940] | 0.227 |
| hrt_final | 3.775 | [3.122, 4.380] | 0.239 |
| hrt_joint_drift | 3.893 | [3.257, 4.512] | 0.246 |

HRT FinalModel exceeds sentiment linear regression by 0.455 Sharpe (paired bootstrap 95% interval [0.049, 0.844]); HRT JointDriftModel exceeds it by 0.573 ([0.198, 0.950]). Intervals use 2,000 paired session resamples with seed 42.

This compares complete strategies with different inputs and sizing. HRT additionally uses sector relevance, residual price features, volatility-aware position sizing, and full 100-bar paths from training sessions to learn headline effects. The comparison does not isolate any one of those differences.

This is the existing holdout, already viewed during model development, rather than a new untouched test set. Hidden challenge returns are unavailable.

PnL curves use unit average absolute position; positive position scaling does not change Sharpe. Raw-position MSE is omitted because HRT emits sized trading positions.

Reproduce with `.venv/bin/python compare_hrt_models.py`.

Files: `comparison.csv`, `comparison.json`, `holdout_predictions.csv`, `comparison.png`, `hrt_fitted_parameters.json`, `manifest.json`, and HRT source snapshots in `sources/`.
