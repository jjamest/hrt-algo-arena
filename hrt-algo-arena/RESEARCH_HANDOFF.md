# Research handoff — October 20, 2026

The strongest completed result in this checkout is the **joint-drift model: 3.916457 holdout Sharpe**, versus **3.774913** for the original repository model. That is **+0.141544 Sharpe**, or **3.75%**. Its submission is [predictions_joint_drift.csv](predictions_joint_drift.csv), containing 10,000 official-format predictions.

| Model | Development OOF, seed 42 | Existing 2,000-session holdout |
| --- | ---: | ---: |
| Original repository model | 3.404369 | 3.774913 |
| Pooled marginal headline effects | 3.447616 | 3.871070 |
| Joint pooled headline effects and intercepts | 3.486769 | **3.916457** |

The pooled marginal-effects research selected a model from 282 distinct configurations using only the first 8,000 sessions, confirmed it under a second CV split, then froze it before holdout evaluation. [Full search, findings, and external research](reports/research/RESEARCH.md).

A separate joint-drift experiment completed concurrently in this shared checkout. It fits overlapping headline responses jointly, pools 294 templates into 50 event families, uses consistent half-bar timing, and includes two intercept terms. It retains the original sector relevance and volatility-based sizing. Its development OOF Sharpe also improves under seed 2026, from 3.383755 to 3.472151. [Joint model report and reproduction instructions](JOINT_MODEL_REPORT.md).

Both candidates were independently checked by reloading their development-only checkpoints and reproducing their saved holdout predictions. The joint checkpoint records training IDs 1000–8999. Both all-data submission checkpoints reproduce their CSVs, with 10,000 finite predictions, unique and correctly ordered official IDs. Future-input exclusion and training-boundary tests are included in the test suites.

Use `artifacts/joint_validation/joint.joblib` to reproduce the reported joint holdout result. Use `artifacts/joint_drift.joblib` for predictions on new data. The latter was refitted on all labelled sessions after evaluation and cannot provide an honest holdout score.

The original `model.py` and `predictions.csv` remain unchanged. The pooled-model submission is separately available as `predictions_improved.csv`. No upload to Arcade or push to GitHub was performed for this handoff.

These are improvements on an **existing, previously evaluated holdout**, not a new untouched test set. The joint model's paired bootstrap 95% interval for improvement is [0.003628, 0.292531], without adjustment for model selection or previous use of the data. Hidden OOS performance is unknown.

```bash
# Run from /Users/mike/algoarean/hrt-algo-arena
../.venv/bin/python -m pytest -q test_research.py tests/test_improved_model.py tests/test_joint_artifacts.py
```

The OHLC volatility and overfitting research is documented with primary sources in the pooled research report: [Garman–Klass](https://www.cmegroup.com/trading/fx/files/a_estimation_of_security_price.pdf), [Rogers–Satchell](https://www.skokholm.co.uk/wp-content/uploads/2016/01/R_Satchell_HLOC.pdf), and [Bailey et al.](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).
