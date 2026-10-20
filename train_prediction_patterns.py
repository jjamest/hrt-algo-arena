"""Audit predictions.csv, compare pattern hypotheses, and train a separate model.

Run: .venv/bin/python train_prediction_patterns.py
Existing submissions and checkpoints are never overwritten.
"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from news_model import performance
from prediction_pattern_model import NormalizedPositionModel, RiskSizedSentimentModel
from sector_drift_model.data import load_sessions, load_split
from sector_drift_model.features import FEATURE_SETS
from sector_drift_model.model import ModelConfig, SectorDriftModel
from sentiment_model import SentimentNewsFeatures

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "prediction_patterns"
MODEL_PATH = ROOT / "artifacts" / "prediction_patterns"
CV_GUIDANCE = "https://scikit-learn.org/stable/common_pitfalls.html#data-leakage"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_submission(oos):
    submission = pd.read_csv(ROOT / "predictions.csv")
    if submission.columns.tolist() != ["headline_id", "pred"]:
        raise ValueError("Expected official headline_id,pred columns.")
    if (not submission.headline_id.is_unique
            or submission.headline_id.tolist() != oos.index.tolist()
            or not np.isfinite(submission.pred).all()):
        raise ValueError("Submission must contain exactly one finite prediction per OOS session, in order.")
    p = submission.set_index("headline_id").pred
    features = pd.DataFrame(SentimentNewsFeatures().transform(oos), index=oos.index,
                            columns=["good", "bad", "neutral", "volatility"])
    features["prediction"] = p
    features["recent_news"] = features[["good", "bad", "neutral"]].sum(axis=1) > 0
    features["volatility_quintile"] = pd.qcut(features.volatility, 5, labels=False) + 1
    summary = {
        "rows": len(p), "missing_values": int(submission.isna().sum().sum()),
        "positive_fraction": float((p > 0).mean()),
        "distribution": p.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
        "lag_correlations": {str(k): float(p.autocorr(k)) for k in (1, 2, 5, 10, 50, 100)},
        "session_id_correlation": float(np.corrcoef(p.index, p)[0, 1]),
        "feature_correlations": features[["good", "bad", "neutral", "volatility", "prediction"]].corr().prediction.to_dict(),
        "matches_existing_sentiment_ridge": submission.equals(pd.read_csv(ROOT / "predictions_sentiment_ridge.csv")),
        "interpretation": "Predictions are positions in basis-point units, not target labels. OOS realized returns are unavailable. Session IDs are not a time series and are never model inputs.",
    }
    groups = []
    for group in ("recent_news", "volatility_quintile"):
        table = features.groupby(group).agg(
            sessions=("prediction", "size"), mean_prediction=("prediction", "mean"),
            mean_absolute_prediction=("prediction", lambda s: s.abs().mean()),
            positive_fraction=("prediction", lambda s: (s > 0).mean()),
            mean_volatility=("volatility", "mean"))
        table.index = table.index.map(str)
        groups.append(table.reset_index(names="group").assign(grouping=group))
    pd.concat(groups, ignore_index=True).to_csv(REPORTS / "submission_groups.csv", index=False)
    write_json(REPORTS / "prediction_audit.json", summary)
    return summary


def candidates():
    specs = {"sentiment_baseline": {"kind": "sentiment", "risk_sizing": False},
             "sentiment_risk_sized": {"kind": "sentiment", "risk_sizing": True}}
    for feature_set in FEATURE_SETS:
        for alpha in (1.0, 10.0, 100.0):
            for penalty in (0.0, 0.1, 1.0):
                name = f"sector_{feature_set}_alpha{alpha:g}_risk{penalty:g}"
                specs[name] = {"kind": "sector", "feature_set": feature_set,
                               "alpha": alpha, "risk_penalty": penalty, "effect_shrinkage": 5.0}
    return specs


def fit_candidate(spec, train, *, effects=None, features=None):
    if spec["kind"] == "sentiment":
        return RiskSizedSentimentModel(spec["risk_sizing"]).fit(train)
    config = ModelConfig(**{k: v for k, v in spec.items() if k != "kind"})
    model = SectorDriftModel(config)
    if effects is None:
        return model.fit(train)
    model.effects_ = effects.effects_.copy()
    model.bar_intercept_ = effects.bar_intercept_
    model.effect_fit_sessions_ = effects.effect_fit_sessions_.copy()
    return model.fit_regression(features, train.returns)


def raw_predictions(model, frame, features=None, *, returns=False):
    if isinstance(model, SectorDriftModel) and features is not None:
        return model.predict_features(features, expected_returns=returns)
    return model.expected_returns(frame) if returns else model.predict(frame)


def evaluate(y, position, mu):
    metrics = performance(y, position)
    # Position MSE has no return-unit interpretation; report expected-return MSE.
    metrics.pop("mse")
    metrics["return_mse"] = float(np.mean((np.asarray(y) - mu) ** 2))
    metrics["return_correlation"] = float(np.corrcoef(y, mu)[0, 1])
    metrics["directional_accuracy"] = float(np.mean(np.sign(y) == np.sign(position)))
    return metrics


def paired_bootstrap(y, baseline, selected, repeats=3000):
    rng = np.random.default_rng(20261020)
    def sharpe(pnl):
        return np.sqrt(252) * pnl.mean(axis=1) / pnl.std(axis=1, ddof=1)
    base_pnl, new_pnl = y * baseline, y * selected
    base_scores, new_scores = [], []
    for start in range(0, repeats, 100):
        ix = rng.integers(0, len(y), (min(100, repeats - start), len(y)))
        base_scores.extend(sharpe(base_pnl[ix]))
        new_scores.extend(sharpe(new_pnl[ix]))
    base_scores, new_scores = np.array(base_scores), np.array(new_scores)
    return {"repeats": repeats, "seed": 20261020,
            "baseline_sharpe_95_percent": np.quantile(base_scores, [0.025, 0.975]).tolist(),
            "selected_sharpe_95_percent": np.quantile(new_scores, [0.025, 0.975]).tolist(),
            "paired_sharpe_difference_95_percent": np.quantile(new_scores - base_scores, [0.025, 0.975]).tolist(),
            "limitation": "Session bootstrap conditional on fitted models; excludes fitting, search, and repeated-holdout-use uncertainty."}


def plot_results(audit, cv_table, heldout):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    original = pd.read_csv(ROOT / "predictions.csv").pred
    axes[0, 0].hist(original, bins=65, color="#28758a")
    axes[0, 0].set(title="Original submission: forecast distribution", xlabel="Basis-point position units", ylabel="Sessions")
    for column, label, color in (("baseline_position", "Sentiment baseline", "#a46a3b"),
                                 ("selected_position", "Selected model", "#28758a")):
        pnl = heldout.returns * heldout[column]
        axes[0, 1].plot((pnl / heldout[column].abs().mean()).cumsum().to_numpy(), label=label, color=color)
    axes[0, 1].set(title="Existing holdout: cumulative normalized PnL", xlabel="Independent sessions in ID order", ylabel="PnL / mean absolute position")
    axes[0, 1].legend(frameon=False)
    top = cv_table.head(7).iloc[::-1]
    axes[1, 0].barh(top.model, top.mean_fold_sharpe, color="#28758a")
    axes[1, 0].set(title="Development CV: leading candidates", xlabel="Mean of five validation-fold Sharpes")
    grouped = heldout.assign(decile=pd.qcut(heldout.selected_return, 10, labels=False, duplicates="drop")).groupby("decile").agg(predicted=("selected_return", "mean"), realized=("returns", "mean"))
    axes[1, 1].plot(grouped.index + 1, grouped.realized * 10000, marker="o", label="Realized", color="#28758a")
    axes[1, 1].plot(grouped.index + 1, grouped.predicted * 10000, marker="o", label="Predicted", color="#a46a3b")
    axes[1, 1].axhline(0, color="#777777", lw=0.7)
    axes[1, 1].set(title="Existing holdout: return calibration", xlabel="Expected-return decile", ylabel="Mean 10-bar return (basis points)")
    axes[1, 1].legend(frameon=False)
    fig.savefig(REPORTS / "analysis.png", dpi=160)
    plt.close(fig)


def train():
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    original_hash = sha256(ROOT / "predictions.csv")
    frame, oos = load_sessions(), load_sessions(oos=True)
    development, holdout, folds = load_split(frame)
    audit = audit_submission(oos)
    specs = candidates()
    records, oof = [], {name: np.full(len(development), np.nan) for name in specs}
    oof_returns = {name: np.full(len(development), np.nan) for name in specs}
    feature_diagnostics = []
    print(f"Audited {audit['rows']:,} forecasts. Comparing {len(specs)} specifications on development folds only.", flush=True)
    for fold in sorted(folds.unique()):
        valid_mask = (folds == fold).to_numpy()
        train_data, valid = development.loc[~valid_mask], development.loc[valid_mask]
        # Both price-response effects and return regression are fitted inside the fold.
        effects = SectorDriftModel().fit_effects(train_data.drop(columns="returns"))
        x_train, x_valid = effects.features(train_data), effects.features(valid)
        assert not set(effects.effect_fit_sessions_) & set(valid.index)
        diag = x_valid.copy().assign(returns=valid.returns, fold=int(fold))
        feature_diagnostics.append(diag)
        for name, spec in specs.items():
            model = fit_candidate(spec, train_data, effects=effects, features=x_train)
            raw_train = raw_predictions(model, train_data, x_train)
            scale = max(float(np.mean(np.abs(raw_train))), 1e-12)
            position = raw_predictions(model, valid, x_valid) / scale
            mu = raw_predictions(model, valid, x_valid, returns=True)
            oof[name][valid_mask], oof_returns[name][valid_mask] = position, mu
            records.append({"model": name, "fold": int(fold), **evaluate(valid.returns, position, mu)})
        print(f"Fold {fold + 1}/5 complete: effects learned from {len(train_data):,} training sessions only.", flush=True)
    cv_scores = pd.DataFrame(records)
    cv_scores.to_csv(REPORTS / "cv_fold_metrics.csv", index=False)
    cv_table = cv_scores.groupby("model").agg(mean_fold_sharpe=("sharpe", "mean"), std_fold_sharpe=("sharpe", "std"), mean_return_mse=("return_mse", "mean")).sort_values("mean_fold_sharpe", ascending=False).reset_index()
    cv_table.to_csv(REPORTS / "cv_comparison.csv", index=False)
    pd.concat(feature_diagnostics).sort_index().to_csv(REPORTS / "development_cross_fitted_features.csv")
    pd.DataFrame(oof, index=development.index).assign(returns=development.returns, fold=folds).to_csv(REPORTS / "development_oof_positions.csv")
    selected_name = str(cv_table.iloc[0].model)
    selected_spec = specs[selected_name]
    print(f"Locked by development CV: {selected_name}. Evaluating existing holdout once.", flush=True)
    # The selected name is locked before reading any holdout outcomes here.
    selected = fit_candidate(selected_spec, development)
    scale = float(np.mean(np.abs(selected.predict(development))))
    validation_model = NormalizedPositionModel(selected, scale)
    baseline = RiskSizedSentimentModel().fit(development)
    baseline_model = NormalizedPositionModel(baseline, float(np.mean(np.abs(baseline.predict(development)))))
    inputs = holdout.drop(columns="returns")
    heldout = holdout[["returns"]].assign(baseline_position=baseline_model.predict(inputs),
               selected_position=validation_model.predict(inputs), baseline_return=baseline_model.expected_returns(inputs),
               selected_return=validation_model.expected_returns(inputs))
    heldout.to_csv(REPORTS / "holdout_predictions.csv")
    joblib.dump(validation_model, MODEL_PATH / "validation.joblib")
    joblib.dump(baseline_model, MODEL_PATH / "baseline_validation.joblib")
    final = fit_candidate(selected_spec, frame)
    final_model = NormalizedPositionModel(final, float(np.mean(np.abs(final.predict(frame)))))
    joblib.dump(final_model, MODEL_PATH / "final.joblib")
    submission = pd.DataFrame({"headline_id": oos.index, "pred": final_model.predict(oos)})
    if len(submission) != len(oos) or not np.isfinite(submission.pred).all():
        raise ValueError("Invalid output predictions.")
    submission.to_csv(ROOT / "predictions_pattern_model.csv", index=False)
    pd.DataFrame({"headline_id": oos.index, "pred": final_model.expected_returns(oos)}).to_csv(ROOT / "predictions_pattern_model_returns.csv", index=False)
    metrics = {
        "selected_name": selected_name, "selected_specification": selected_spec,
        "candidate_count": len(specs), "development_sessions": len(development), "holdout_sessions": len(holdout),
        "selected_mean_fold_cv_sharpe": float(cv_table.iloc[0].mean_fold_sharpe),
        "baseline_mean_fold_cv_sharpe": float(cv_table.set_index("model").loc["sentiment_baseline", "mean_fold_sharpe"]),
        "baseline_holdout": evaluate(heldout.returns, heldout.baseline_position, heldout.baseline_return),
        "selected_holdout": evaluate(heldout.returns, heldout.selected_position, heldout.selected_return),
        "bootstrap": paired_bootstrap(heldout.returns.to_numpy(), heldout.baseline_position.to_numpy(), heldout.selected_position.to_numpy()),
        "validation_training_ids": [int(development.index.min()), int(development.index.max())],
        "holdout_ids": [int(holdout.index.min()), int(holdout.index.max())],
        "final_training_sessions": len(frame), "submission_sessions": len(submission),
        "submission_units": "Relative position; one fixed training-derived normalization gives mean absolute fitted training position 1. Return estimates are exported separately in fractional-return units.",
        "cv_note": "20 predeclared candidates, five saved shuffled folds. All learned effects, regressions, scalers, and position scales fitted within training folds. Selected CV results are not nested CV or unbiased final estimates.",
        "holdout_note": "Existing 2,000-session holdout has already been examined in previous repo experiments. It is excluded from fitting/selection here but is not a new untouched test set. Hidden OOS returns are unavailable.",
        "features_note": "Only bars 0..49 and headlines through bar 49. No session IDs, original submission predictions, future news/prices, or OOS labels are training inputs. Sector model reuses sector_drift_model. Event responses are fitted from training-session visible prices only.",
        "original_submission_sha256": original_hash,
        "data_sha256": {p.name: sha256(p) for p in sorted((ROOT / "data").glob("*.parquet"))},
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [ROOT / "train_prediction_patterns.py", ROOT / "prediction_pattern_model.py", ROOT / "sector_drift_model/model.py", ROOT / "sector_drift_model/features.py", ROOT / "sector_drift_model/data.py", ROOT / "sentiment_model.py", ROOT / "news_model.py", ROOT / "company_features.py"]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "cv_guidance": CV_GUIDANCE,
    }
    if isinstance(final, SectorDriftModel):
        write_json(REPORTS / "fitted_parameters.json", final.details())
    write_json(REPORTS / "metrics.json", metrics)
    diagnostics = pd.concat(feature_diagnostics).sort_index()
    development_patterns = diagnostics.corr(numeric_only=True).returns.drop(["returns", "fold"])
    development_patterns.to_csv(REPORTS / "development_feature_correlations.csv")
    plot_results(audit, cv_table, heldout)
    write_report(audit, metrics, cv_table, development_patterns)
    assert sha256(ROOT / "predictions.csv") == original_hash, "Original submission was modified."
    print(json.dumps({k: metrics[k] for k in ("selected_name", "selected_mean_fold_cv_sharpe", "baseline_holdout", "selected_holdout", "bootstrap")}, indent=2), flush=True)
    return metrics


def write_report(audit, metrics, cv_table, correlations):
    groups = pd.read_csv(REPORTS / "submission_groups.csv")
    no_news = groups.loc[(groups.grouping == "recent_news") & (groups.group.str.lower() == "false")].iloc[0]
    b, s = metrics["baseline_holdout"], metrics["selected_holdout"]
    interval = metrics["bootstrap"]["paired_sharpe_difference_95_percent"]
    rows = "\n".join(f"| {r.model} | {r.mean_fold_sharpe:.3f} | {r.std_fold_sharpe:.3f} |" for r in cv_table.head(8).itertuples())
    feature_rows = "\n".join(f"| {name} | {value:.4f} |" for name, value in correlations.items())
    text = f"""# Prediction patterns and trained model

The original `predictions.csv` contains {audit['rows']:,} valid forecasts, IDs 11000–20999, and no realized labels. It exactly matches the existing sentiment ridge output. Forecast magnitudes are basis-point position units, as documented by the original trainer. It is not valid to train on those predictions as if they were true returns.

## Patterns in the original submission

- {100 * audit['positive_fraction']:.2f}% of predictions are positive; the median is {audit['distribution']['50%']:.3f} and the mean is {audit['distribution']['mean']:.3f}. Sign imbalance alone does not prove miscalibration.
- {int(no_news.sessions):,} sessions have no headlines during bars 40–49. Only {100 * no_news.positive_fraction:.2f}% have positive predictions, and their average forecast is {no_news.mean_prediction:.3f}. This is a behavior to investigate, not proof those predictions are wrong.
- Good-news weight correlates {audit['feature_correlations']['good']:.3f} with forecasts; bad-news weight correlates {audit['feature_correlations']['bad']:.3f}. Volatility correlation is {audit['feature_correlations']['volatility']:.3f}.
- Prediction lag-1 correlation is {audit['lag_correlations']['1']:.5f}, and session-ID correlation is {audit['session_id_correlation']:.4f}. The checked lags show little linear ordering structure. Synthetic sessions are separate examples; session IDs and forecast lags are excluded from model inputs.
- Average absolute position is similar across volatility quintiles (see `submission_groups.csv`). This motivates testing explicit variance-based sizing.

## Model ideas and training

Compare the existing four-feature sentiment regression, the same regression with inverse-variance sizing, and sector drift models with either core features or additional price features. Core features are learned sector-relevant remaining news response, price level after subtracting estimated news response, and three-bar residual momentum. Additional features cover residual one-/ten-bar momentum, close location, and the last opening gap. Sector membership is inferred from company suffixes and the dominant sector among visible companies; it is a proxy rather than a supplied label. News effects assume a ten-bar linear response with a half-bar onset. These rules reuse the existing `sector_drift_model` package.

There are {metrics['candidate_count']} predeclared specifications: two sentiment baselines and 18 sector variants (two feature sets × three ridge alphas × three risk penalties). Effect shrinkage stays fixed at 5. Each fold fits its own event-response coefficients from visible training prices, its own target regression/scaler, and its own position normalization. Hyperparameters are ranked by mean validation-fold challenge Sharpe. Fold assignment follows the existing five saved folds across 8,000 development sessions. This prevents validation data from entering learned preprocessing, following [scikit-learn's leakage guidance]({CV_GUIDANCE}).

Cross-fitted development-feature correlations with realized returns (exploratory marginal relationships; not causal effects):

| Feature | Target correlation |
| --- | ---: |
{feature_rows}

Leading development results:

| Specification | Mean fold Sharpe | Fold standard deviation |
| --- | ---: | ---: |
{rows}

The selected specification is **`{metrics['selected_name']}`**, locked before this run's holdout evaluation. Selection-fold scores are optimistic due to model selection and are not nested-CV estimates.

## Evaluation on the existing 2,000-session holdout

| Model | Sharpe | Position/return correlation | Expected-return MSE | Direction accuracy |
| --- | ---: | ---: | ---: | ---: |
| Sentiment baseline | {b['sharpe']:.3f} | {b['correlation']:.3f} | {b['return_mse']:.8f} | {100*b['directional_accuracy']:.2f}% |
| Selected model | {s['sharpe']:.3f} | {s['correlation']:.3f} | {s['return_mse']:.8f} | {100*s['directional_accuracy']:.2f}% |

Sharpe difference: {s['sharpe'] - b['sharpe']:+.3f}; paired-session bootstrap 95% interval [{interval[0]:.3f}, {interval[1]:.3f}] using 3,000 resamples. Intervals condition on fitted models and omit uncertainty from training, searching, and earlier holdout reuse. The challenge uses sqrt(252) times session-profit mean divided by session-profit standard deviation. Profits equal position × provided return. Return MSE uses separate expected-return forecasts rather than positions.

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
"""
    (REPORTS / "report.md").write_text(text)


if __name__ == "__main__":
    train()
