# HRT comparison and LightGBM overfitting diagnosis

The measurements show a clear LightGBM generalization gap. The structured HRT model generalizes better on the same sessions and folds.

All five Parquet input files match byte-for-byte between projects. Training is on sessions 1000–8999; the reserved holdout is 9000–10999. The exact saved five-fold assignments are reused. Each reference model is refitted separately inside every development fold, then fitted on all 8,000 development sessions for the train/holdout scores. Scores below use the same annualized Sharpe formula. OOF scores pool all 8,000 validation predictions.

| Model | Training Sharpe | OOF CV Sharpe | Holdout Sharpe |
| --- | ---: | ---: | ---: |
| Current LightGBM | 3.781 | 2.726 | 2.794 |
| Current sentiment ridge | 2.977 | 2.953 | 3.320 |
| HRT FinalModel (checked-in model) | 3.503 | 3.404 | 3.775 |
| HRT JointDriftModel (experimental snapshot) | 3.492 | 3.462 | 3.893 |

The notebook's earlier LightGBM score of 3.589 combines 8,000 fitted development sessions and 2,000 holdout sessions. It is an optimistic descriptive backtest, not an out-of-sample score. The pure development training score is 3.781, versus pooled OOF 2.726 and holdout 2.794.

## Controlled LightGBM capacity check

This experiment uses development cross-validation only. The tree-count curve holds 13 features, seven leaves, learning rate 0.04, minimum child samples 100, and L2 penalty 20 fixed. Increasing trees improves training Sharpe while validation Sharpe falls. That is direct evidence of fitting training noise.

| Configuration | Mean fold training Sharpe | Mean fold validation Sharpe | Pooled OOF Sharpe |
| --- | ---: | ---: | ---: |
| 13_features_7_leaves_25_trees | 3.254 | 2.784 | 2.783 |
| 13_features_7_leaves_50_trees | 3.373 | 2.784 | 2.783 |
| 13_features_7_leaves_100_trees | 3.582 | 2.781 | 2.777 |
| 13_features_7_leaves_200_trees | 3.876 | 2.732 | 2.726 |
| 13_features_7_leaves_400_trees | 4.230 | 2.618 | 2.604 |
| 4_features_same_200_trees | 3.771 | 2.721 | 2.715 |
| 13_features_shallow_regularized | 3.252 | 2.926 | 2.924 |

Removing magnitude inputs alone does not fix the problem: the four-feature, 200-tree version has OOF Sharpe 2.715. Stronger regularization (three leaves, depth two, 100 trees, minimum child samples 300, L2 penalty 100) improves OOF to 2.924, still below sentiment ridge's 2.953. These diagnostic alternatives were not used to replace the saved model or submission.

## Why the HRT model is different

- It estimates template-specific price drifts, rather than asking trees to discover the structure from aggregate sentiment and magnitude counts.
- It weights news by the session's dominant sector, reconstructs the price path implied by headlines, and adds residual price level and short-term momentum.
- It blends close-return volatility with an OHLC volatility estimate and uses volatility in position sizing. Our models add volatility as an input, which is a different operation.
- Its effect estimation can use the complete 100-bar paths of training sessions. This is permitted training information; validation and holdout session IDs are excluded. Its predictions still use only bars/news 0–49.
- The experimental joint model pools event families and estimates overlapping headline responses jointly. Its captured configuration is reported separately from the checked-in FinalModel.

Consequently, this is a comparison of complete modeling approaches, not an isolated tree-versus-linear algorithm test. HRT also has different features, training supervision, and position sizing. Its output is a risk-adjusted position score, so comparing raw forecast MSE to our fractional-return predictions would be misleading.

The reference workspace was edited during this run (improved_model.py). These scores use the captured source snapshot, not any subsequent revision. The experimental JointDriftModel snapshot uses offset=1.0; the live file may use different defaults.

## Practical conclusion

Favor the HRT FinalModel or the simple ridge baseline over the current LightGBM on the available validation evidence. If retaining LightGBM, reduce capacity and select boosting rounds inside cross-validation. A structural news-drift predictor with a small validated residual correction is a more promising direction than growing more trees over the current inputs. The hidden leaderboard returns remain unknown.

No reference source, default model artifact, or submission CSV was changed by this comparison. Detailed predictions, fold scores, source hashes, data hashes, and diagnostic configurations are saved beside this report.
