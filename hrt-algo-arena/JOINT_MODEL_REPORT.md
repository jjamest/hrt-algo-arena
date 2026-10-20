# Joint-drift model improvement

Source: [jjamest/hrt-algo-arena](https://github.com/jjamest/hrt-algo-arena), initial commit `3e68c52`.

The improved model raises reserved-session Sharpe from **3.775 to 3.916** (+0.142). Development cross-validation also improves on both tested fold assignments. Its submission is `predictions_joint_drift.csv`: 10,000 finite positions in the challenge's `headline_id,pred` format. The upstream submission remains available separately.

| Evaluation | Original | Improved |
| --- | ---: | ---: |
| Development, five folds, seed 42 | 3.4044 | 3.4868 |
| Development, five folds, seed 2026 | 3.3838 | 3.4722 |
| Reserved 2,000 sessions | 3.7749 | 3.9165 |

The paired bootstrap 95% interval for the reserved-session Sharpe difference is **[0.004, 0.293]**. This measures sampling uncertainty for the fixed predictions; it does not correct for development model selection or earlier use of this dataset. The 2,000-session split was reserved during this run, but had been evaluated in earlier workspace research. Hidden out-of-sample performance remains unknown.

## What changed

The original model estimates each of 294 wording templates separately from average subsequent price moves. Such averages mix together effects of overlapping headlines. `improved_model.py` groups wording variants into 50 event families, then fits their overlapping ten-bar drift paths jointly. An L2 penalty of 5 stabilizes rare families. Sector relevance continues to depend on the distinct companies in news visible by bar 49.

The original model's price path and remaining-drift score use inconsistent one-bar offsets. The new model uses a consistent half-bar convention: a bar-40 headline retains 0.05 of its total drift and a bar-49 headline retains 0.95. After subtracting the news-implied path, it retains the original residual price-level and three-bar momentum inputs. Two intercept terms allow both a volatility-proportional baseline and a constant fractional-return adjustment. Larger momentum feature sets did not improve development results.

Volatility stays in the model because inverse-variance position sizing improves development scores. The risk estimate is the equal-weight mean of close-to-close log-return volatility and Garman–Klass OHLC volatility, computed entirely within bars 0–49. The existing signal-dependent denominator, `1 + 0.1 * z**2`, tempers large positions. Exported values are **positions**, not calibrated fractional-return forecasts.

At equal mean absolute position size, reserved-session profit standard deviation falls from 0.012254 to 0.012043, and maximum cumulative drawdown falls from 0.1248 to 0.1208. These normalized comparisons do not assume a fixed account size.

![Comparison](reports/joint_drift/comparison.png)

## Use and reproduce

Run from this repository:

```bash
../.venv/bin/python finalize_joint.py
../.venv/bin/python -m pytest -q tests/test_improved_model.py tests/test_joint_artifacts.py
```

`finalize_joint.py` recomputes five-fold development predictions for both seeds, evaluates the fixed candidate on the reserved split, then refits it on all 10,000 labelled sessions and exports the submission. `--reuse-development` explicitly reuses the saved development prediction CSVs for a faster rerun. Dependencies are in `requirements.txt`.

```python
import joblib
import sessions

model = joblib.load("artifacts/joint_drift.joblib")
predictions = model.predict_frame(sessions.get_oos_data())
one_position = model.predict(sessions.get_oos_data().iloc[0])
```

Keep `improved_model.py`, `model.py`, and `sessions.py` next to the artifact when loading it. `artifacts/joint_validation/joint.joblib` is fitted only on sessions 1000–8999 and reproduces the reserved predictions. The final `artifacts/joint_drift.joblib` includes all labelled sessions and must not be used to claim a reserved-session result.

`reports/joint_drift/results.json` records exact scores, risk ablations, source and submission hashes, and uncertainty. `reports/joint_drift/*_development_research.json` records the development experiments; the selected configuration was fixed before this run's reserved-session evaluation. Prediction tests verify training boundaries, future-input exclusion, timing, price-scale invariance, invalid-input handling, and artifact reproduction.

Nothing has been submitted to Arcade.
