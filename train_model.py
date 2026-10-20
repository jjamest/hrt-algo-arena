"""Fit on development data, evaluate once on held-out sessions, then refit for submission."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from news_model import CATEGORIES, CHANNELS, TIME_BASES, NewsReturnModel, build_features, classify_headline, performance, sharpe_scorer

ROOT = Path(__file__).resolve().parent


def load_sessions(data_dir: Path, split: str, *, include_closes: bool = False) -> pd.DataFrame:
    """Preserve sessions with no headlines; never load prices or news after bar 49."""
    columns = ["session", "bar_ix", "close"] if include_closes else ["session", "bar_ix"]
    bars = pd.read_parquet(data_dir / f"{split}_bars.parquet", columns=columns)
    index = pd.Index(np.sort(bars.loc[bars.bar_ix <= 49, "session"].unique()), name="session")
    news = pd.read_parquet(data_dir / f"{split}_headlines.parquet")
    news = news.loc[news.bar_ix.between(0, 49)].sort_values(["session", "bar_ix"], kind="stable")
    grouped = news.groupby("session", sort=False)
    frame = pd.DataFrame(index=index)
    if include_closes:
        close = bars.loc[bars.bar_ix.between(0, 49)].pivot(index="session", columns="bar_ix", values="close").reindex(index)
        frame["close"] = list(close.to_numpy())
    for destination, source in (("headlines", "headline"), ("headline_bars", "bar_ix")):
        frame[destination] = grouped[source].agg(list).reindex(index).map(lambda value: value if isinstance(value, list) else [])
    if split == "ins":
        labels = pd.read_parquet(data_dir / "ins_returns.parquet").set_index("session")
        if not labels.index.is_unique or set(labels.index) != set(index):
            raise ValueError("Return labels must match each in-sample session exactly once.")
        frame = frame.join(labels[["returns"]], validate="one_to_one")
        if not np.isfinite(frame.returns).all():
            raise ValueError("Training returns must be finite.")
    return frame


def save_backtest_data(ins: pd.DataFrame, output_dir: Path) -> None:
    """Save raw pre-decision inputs, labels, and reproducible development folds."""
    directory = Path(output_dir) / "data" / "backtest"
    directory.mkdir(parents=True, exist_ok=True)
    boundary = int(0.8 * len(ins))
    development, holdout = ins.iloc[:boundary], ins.iloc[boundary:]
    development.to_parquet(directory / "development.parquet")
    holdout.to_parquet(directory / "holdout.parquet")
    assignments = pd.DataFrame(index=development.index, data={"returns": development.returns, "fold": -1})
    for fold, (_, validation) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(development)):
        assignments.iloc[validation, assignments.columns.get_loc("fold")] = fold
    assignments.to_csv(directory / "cv_folds.csv")
    (directory / "split_manifest.json").write_text(json.dumps({
        "development_sessions": len(development), "holdout_sessions": len(holdout),
        "development_id_range": [int(development.index.min()), int(development.index.max())],
        "holdout_id_range": [int(holdout.index.min()), int(holdout.index.max())],
        "fold_seed": 42, "fold_count": 5, "maximum_input_bar": 49,
        "target": "market-adjusted close_59 / close_49 - 1 (provided returns)",
        "usage": "Tune only on development folds. The holdout is for final evaluation. Refit relationship estimation inside every training fold.",
    }, indent=2) + "\n")


def event_audit(frame: pd.DataFrame, split: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for headlines in frame.headlines:
        for headline in headlines:
            rows.append({"headline": headline, **asdict(classify_headline(headline))})
    events = pd.DataFrame(rows)
    counts = events.groupby(["category", "matched_template"]).size().rename("headlines").reset_index()
    counts.insert(0, "split", split)
    return counts, {
        "headlines": len(events),
        "matched_templates": int(events.matched_template.sum()),
        "unknown_headlines": sorted(events.loc[~events.matched_template, "headline"].unique().tolist()),
    }


def train(data_dir: Path = ROOT / "data", output_dir: Path = ROOT) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    reports, artifacts = output_dir / "reports", output_dir / "artifacts"
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    ins = load_sessions(data_dir, "ins")
    save_backtest_data(ins, output_dir)
    if len(ins) < 100:
        raise ValueError("Need at least 100 sessions for development and holdout evaluation.")
    # Synthetic sessions are independent examples. Reserve the final 20% by ID;
    # shuffle only the development sessions inside cross-validation.
    boundary = int(len(ins) * 0.8)
    development, holdout = ins.iloc[:boundary], ins.iloc[boundary:]
    x_dev = build_features(development)
    x_dev.assign(returns=development.returns).to_parquet(output_dir / "data" / "backtest" / "development_news_features.parquet")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    regression = make_pipeline(StandardScaler(), Ridge())
    search = GridSearchCV(
        regression,
        {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
        scoring={"sharpe": sharpe_scorer, "neg_mse": "neg_mean_squared_error"},
        refit="sharpe", cv=cv, n_jobs=1, error_score="raise",
    )
    print(f"Selecting ridge alpha with 5-fold CV on {len(development):,} development sessions.", flush=True)
    search.fit(x_dev, development.returns)
    print(f"Selected alpha={search.best_params_['ridge__alpha']:g}; evaluating {len(holdout):,} reserved sessions.", flush=True)

    # No changes to rules, time bases, feature design, or alpha after this evaluation.
    x_holdout = build_features(holdout)
    x_holdout.assign(returns=holdout.returns).to_parquet(output_dir / "data" / "backtest" / "holdout_news_features.parquet")
    holdout_pred = search.predict(x_holdout)
    heldout = holdout[["returns"]].assign(pred=holdout_pred)
    heldout.to_csv(reports / "holdout_predictions.csv")
    oof = cross_val_predict(clone(search.best_estimator_), x_dev, development.returns, cv=cv, n_jobs=1)
    development[["returns"]].assign(pred=oof).to_csv(reports / "news_ridge_cv_predictions.csv")
    keyword = holdout.headlines.map(lambda headlines: sum(("secures" in headline) - ("decline" in headline) for headline in headlines))
    metrics = {
        "task": "Market-adjusted return from close of bar 49 to close of bar 59",
        "stack": "news -> rule-based event classification + signed values + age weights -> scaled ridge -> return",
        "categories": list(CATEGORIES), "channels": list(CHANNELS), "time_bases": list(TIME_BASES),
        "feature_count": x_dev.shape[1], "selected_alpha": search.best_params_["ridge__alpha"],
        "cv": {"folds": 5, "shuffle": True, "seed": 42, "selection_metric": "mean fold Sharpe", "best_mean_sharpe": float(search.best_score_)},
        "development_session_range": [int(development.index.min()), int(development.index.max())],
        "holdout_session_range": [int(holdout.index.min()), int(holdout.index.max())],
        "development_fitted": performance(development.returns, search.predict(x_dev)),
        "holdout": performance(holdout.returns, holdout_pred),
        "development_selected_parameter_oof": performance(development.returns, oof),
        "holdout_constant_baseline": performance(holdout.returns, np.ones(len(holdout))),
        "holdout_keyword_baseline": performance(holdout.returns, keyword),
        "evaluation_note": "The holdout is evaluated before the final refit. Final refit training scores are not out-of-sample evidence. Hidden submission returns are unavailable.",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "data_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(data_dir.glob("*.parquet"))},
    }
    cv_report = pd.DataFrame(search.cv_results_)
    selected_columns = ["param_ridge__alpha", "mean_test_sharpe", "std_test_sharpe", "mean_test_neg_mse", "rank_test_sharpe"]
    cv_report[selected_columns].sort_values("rank_test_sharpe").to_csv(reports / "cv_results.csv", index=False)
    audits = []
    for name, frame in (("development", development), ("holdout", holdout)):
        counts, coverage = event_audit(frame, name)
        audits.append(counts)
        metrics[f"{name}_event_coverage"] = coverage

    # Refit the chosen specification on every labelled session for the real submission.
    x_all = pd.concat([x_dev, x_holdout])
    final_regression = clone(search.best_estimator_).fit(x_all, ins.returns)
    model = NewsReturnModel(final_regression)
    joblib.dump(model, artifacts / "news_ridge.joblib")
    scaler, ridge = final_regression.named_steps["standardscaler"], final_regression.named_steps["ridge"]
    pd.DataFrame({"feature": x_all.columns, "coefficient_standardized": ridge.coef_, "coefficient_raw": ridge.coef_ / scaler.scale_}).to_csv(reports / "ridge_coefficients.csv", index=False)

    oos = load_sessions(data_dir, "oos")
    pred = model.predict(oos)
    if len(pred) != len(oos) or not np.isfinite(pred).all():
        raise ValueError("Every out-of-sample session needs one finite prediction.")
    # Use the official writer's ID/column checks, rather than recreating its format.
    from data import sessions
    if data_dir.resolve() == (ROOT / "data").resolve():
        sessions.write_submission(prediction_df=oos.assign(pred=pred), path=output_dir / "predictions.csv")
    else:
        pd.DataFrame({"headline_id": oos.index, "pred": pred}).to_csv(output_dir / "predictions.csv", index=False)
    metrics["submission_sessions"] = len(oos)
    metrics["submission_pred_range"] = [float(pred.min()), float(pred.max())]
    counts, metrics["submission_event_coverage"] = event_audit(oos, "submission")
    audits.append(counts)
    pd.concat(audits).to_csv(reports / "event_coverage.csv", index=False)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")

    examples = ["Company reports a loss of 40", "Company adds 40", "Company reports a loss of 12%", "Company secures $500M contract with a global retailer", "Company announces $1.2B share buyback program"]
    (reports / "example_classifications.json").write_text(json.dumps([{ "headline": text, **asdict(classify_headline(text))} for text in examples], indent=2) + "\n")
    plot_holdout(heldout, reports / "holdout_performance.png")
    print(json.dumps({key: metrics[key] for key in ("selected_alpha", "holdout", "holdout_keyword_baseline", "submission_sessions")}, indent=2), flush=True)
    return {"model": model, "metrics": metrics, "holdout": heldout, "cv_results": cv_report[selected_columns], "submission": oos.assign(pred=pred)}


def plot_holdout(heldout: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pnl = heldout.returns * heldout.pred
    normalized = pnl / heldout.pred.abs().mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    axes[0].plot(np.arange(1, len(heldout) + 1), normalized.cumsum(), color="#176c83")
    axes[0].set(title="Reserved holdout: cumulative PnL", xlabel="Independent sessions (session-ID order)", ylabel="PnL / mean absolute position")
    bins = pd.qcut(heldout.pred, 10, labels=False, duplicates="drop")
    grouped = heldout.assign(decile=bins).groupby("decile").agg(pred=("pred", "mean"), realized=("returns", "mean"))
    axes[1].plot(grouped.index + 1, 100 * grouped.realized, marker="o", color="#176c83", label="Realized")
    axes[1].plot(grouped.index + 1, 100 * grouped.pred, marker="o", color="#b85c38", label="Predicted")
    axes[1].axhline(0, color="gray", linewidth=0.7)
    axes[1].set(title="Holdout return by prediction decile", xlabel="Prediction decile (low to high)", ylabel="Mean 10-bar return (%)")
    axes[1].legend(frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir)
