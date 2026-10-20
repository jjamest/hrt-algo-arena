# Headline pooling research — October 20, 2026

The development-selected model in this search improves the existing 2,000-session holdout Sharpe from **3.774913 to 3.871070**, a gain of **0.096157**, or **2.55%**. It pools headline wording variants, uses consistent half-bar response timing, and applies a small ridge penalty to the original three features. The original sector relevance and volatility-based position sizing are retained. A separate concurrent joint-drift experiment subsequently completed at **3.916457**; see the combined [research handoff](../../RESEARCH_HANDOFF.md) for the strongest completed submission.

| Evaluation | Original repository model | Selected pooled model |
| --- | ---: | ---: |
| Development 5-fold OOF, seed 42 | 3.404369 | 3.447616 |
| Development 5-fold OOF, seed 137 | 3.397522 | 3.442091 |
| Existing holdout, sessions 9000–10999 | 3.774913 | 3.871070 |

The paired bootstrap 95% interval for the holdout Sharpe difference is **[-0.003539, 0.197996]**. The improvement is promising but does not establish a statistically conclusive gain. This bootstrap assumes independent sessions and does not correct for the search or previous research. The holdout has been reported in earlier workspace experiments; it is not a newly untouched test set. Hidden OOS returns remain unavailable.

![Holdout comparison](holdout_comparison.png)

## Research and selection

All candidate selection in this run used sessions 1000–8999. The holdout was excluded from headline effect fitting, regression fitting, and hyperparameter selection. News effects were relearned inside every CV training fold. Complete 100-bar paths were allowed for **training sessions only**; prediction uses OHLC bars 0–49 and news published by bar 49.

The first stage tested 240 configurations on seed 42: four effect estimators, five feature sets, two ridge penalties, three volatility estimators, and two signal saturation settings. A subsequent sizing search evaluated 48 configurations under both seeds 42 and 137, including a direct second-moment objective, alternative signal scaling, and additional saturation settings. Across stages there were **282 distinct configurations**, after removing duplicates. An intermediate 18-finalist run is also retained.

The best mean CV score was 3.444917 with saturation K=0.2. The selected model scored 3.444853 with K=0.1. Before holdout evaluation, the original sizing rule was retained because the difference was less than 0.001. The frozen configuration, timestamp, and dataset checksums are in `selected_config.json`.

| Effect estimator, best first-stage configuration | Seed-42 OOF Sharpe |
| --- | ---: |
| Pooled wording families | 3.447616 |
| Three effect clusters | 3.419147 |
| Separate template estimates | 3.414058 |
| Joint regression of overlapping event responses | 3.413646 |

The richer seven- and eleven-price-feature sets peaked at 3.409503 and 3.416896. Separate positive/negative coefficients peaked at 3.431039. A nonlinear feature set peaked at 3.438638. Neither justified replacing the three-feature model. Direct second-moment fitting also failed to beat the selected model across the repeated CV comparisons.

The selected model estimates wording-family effects by pooling the original marginal event-response estimates using training headline counts. It uses a ten-bar ramp with half of the event bar elapsed: a bar-49 headline has 95% of its drift remaining. Its regression inputs are remaining headline drift, the unexplained observed price level change, and three-bar residual momentum. The feature scaling and ridge fit are learned from each training fold; alpha=10.0. The final position uses the original equal blend of close-return and Garman–Klass volatility, with K=0.1 saturation. Predictions are proportional **positions**, not calibrated fractional-return forecasts.

## External research

Garman and Klass provide the foundation for combining OHLC information to estimate volatility more efficiently under their diffusion assumptions. The synthetic data must still determine which estimator works here. [Original paper, CME-hosted copy](https://www.cmegroup.com/trading/fx/files/a_estimation_of_security_price.pdf).

Rogers and Satchell derive an OHLC variance estimator that accommodates nonzero drift. That motivated testing their estimator alongside the original blend. It did not provide a sufficiently consistent CV improvement here. [Original paper, author-hosted copy](https://www.skokholm.co.uk/wp-content/uploads/2016/01/R_Satchell_HLOC.pdf).

Bailey, Borwein, López de Prado, and Zhu explain why repeated strategy selection can overfit a backtest and why a repeatedly used holdout cannot certify generalization. This motivated logging the full search, checking a second fold split, freezing before evaluation, and explicitly reporting uncertainty. We did not compute their probability-of-backtest-overfitting statistic. [The Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).

The direct second-moment experiment followed a separate algebraic hypothesis: for a linear position basis F, fitting the constant 1 to return × F estimates coefficients proportional to E[r²FFᵀ]⁻¹E[rF]. It targets the ratio of expected PnL to its second moment. It remained a development experiment because its validation performance was weaker.

## Files and reproduction

The submission is `../../predictions_improved.csv`: 10,000 rows in official `headline_id,pred` format. It was generated after refitting the frozen model on all 10,000 labelled sessions. Nothing was uploaded to Arcade or pushed to GitHub.

`../../artifacts/validation/improved.joblib` is trained on the 8,000 development sessions and reproduces the saved holdout predictions. `../../artifacts/improved.joblib` is trained on all labelled sessions and must not be used to claim holdout performance. The original `model.py` and `predictions.csv` remain byte-identical to Git HEAD.

From `/Users/mike/algoarean/hrt-algo-arena`, using the existing environment:

```bash
../.venv/bin/python research.py
../.venv/bin/python research.py --configs reports/research/sizing_candidates.json --seed 42 --tag sizing
../.venv/bin/python research.py --configs reports/research/sizing_candidates.json --seed 137 --tag sizing
../.venv/bin/python train_improved.py
../.venv/bin/python -m pytest -q test_research.py
```

`train_improved.py` uses the saved frozen configuration and validates dataset checksums; it does not tune on holdout. The first full search takes about 90 seconds in this environment; cached repeated comparisons take about 25 seconds. The intermediate finalist search can be reproduced with `research.py --configs reports/research/finalists.json --seed 137`.

To predict after loading the all-data checkpoint:

```python
import joblib
import sessions

fitted = joblib.load("artifacts/improved.joblib")
positions = fitted.predict(sessions.get_oos_data())
position = fitted.predict_row(sessions.get_oos_data().iloc[0])
```

The ten focused tests check future-bar/news and target-column invariance, headline-family pooling, timing, invalid prices, and the invariance of all four effect estimators to heldout-session prices and headlines. Separate verification reloads each checkpoint, reproduces saved predictions, and checks submission IDs, row count, finite values, and ordering. Exact metrics, search tables, OOF predictions, checkpoints, software versions, and checksums are saved beside this report or under `artifacts`.
