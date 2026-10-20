"""Train with development CV, then backtest a saved development-only model.

Run from the workspace: python -m sector_drift_model.backtest train
Reproduce holdout only: python -m sector_drift_model.backtest evaluate
"""

import argparse
from dataclasses import asdict
from itertools import product
import json
import os
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .data import DEFAULT_DATA, WORKSPACE, load_sessions, load_split
from .model import ModelConfig, SectorDriftModel

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sharpe(pnl):
    pnl = np.asarray(pnl, dtype=float)
    sd = pnl.std(ddof=1)
    return float(np.sqrt(252) * pnl.mean() / sd) if sd > 0 else 0.0


def metrics(returns, positions, expected_returns=None):
    y, p = np.asarray(returns, dtype=float), np.asarray(positions, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) < 2 or not np.isfinite([y, p]).all():
        raise ValueError("Expected matching finite return/position vectors with at least two sessions.")
    active = p != 0
    result = {"sessions": len(y), "sharpe": sharpe(y * p),
              "position_return_correlation": float(np.corrcoef(y, p)[0, 1]) if p.std() > 0 and y.std() > 0 else 0.0,
              "active_fraction": float(active.mean()),
              "directional_accuracy": float(np.mean(np.sign(y[active]) == np.sign(p[active]))) if active.any() else 0.0,
              "gross_return_bps_per_unit_exposure": float(1e4 * np.sum(y * p) / np.sum(np.abs(p))) if active.any() else 0.0}
    if expected_returns is not None:
        mu = np.asarray(expected_returns)
        if mu.shape != y.shape or not np.isfinite(mu).all():
            raise ValueError("Expected-return forecasts must match the finite target vector.")
        result["forecast_mse"] = float(np.mean((y - mu) ** 2))
        result["forecast_correlation"] = float(np.corrcoef(y, mu)[0, 1]) if mu.std() > 0 and y.std() > 0 else 0.0
    return result


def candidates():
    # Freeze the search before fitting. First-stage assumptions are fixed.
    return [ModelConfig(feature_set=fs, alpha=alpha, risk_penalty=k)
            for fs, alpha, k in product(("core", "price"), (1.0, 10.0, 100.0), (0.0, 0.1))]


def prediction_frame(frame, model):
    inputs = frame.drop(columns="returns")
    features = model.features(inputs)
    return pd.DataFrame({"returns": frame.returns,
                         "pred": model.predict_features(features),
                         "expected_return": model.predict_features(features, expected_returns=True)}, index=frame.index)


def train(data_dir=DEFAULT_DATA, output_dir=ROOT):
    output_dir = Path(output_dir)
    reports, artifacts = output_dir / "reports", output_dir / "artifacts"
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    frame = load_sessions(data_dir)
    development, holdout, folds = load_split(frame)
    configs = candidates()
    write_json(reports / "search_space.json", [asdict(c) for c in configs])
    write_json(reports / "protocol.json", {
        "development_ids": development.index.tolist(), "holdout_ids": holdout.index.tolist(),
        "input_bars": [0, 49], "target_exit_bar": 59,
        "effect_fit": "Joint overlapping 10-bar event kernels on training-session bars 1..49 only",
        "selection": "Highest pooled development OOF challenge Sharpe; 12 fixed candidates",
        "holdout_usage": "Score once after selection; checkpoint fitted on development only",
        "caveat": "This workspace holdout was used by earlier experiments; it is not a new lockbox.",
    })
    pd.DataFrame({"fold": folds}).to_csv(reports / "cv_folds.csv")
    positions = np.zeros((len(development), len(configs)))
    forecasts = np.zeros_like(positions)
    started = time.monotonic()
    for fold in sorted(folds.unique()):
        train_frame = development.loc[folds != fold]
        valid_frame = development.loc[folds == fold]
        # Refit learned effects inside each outer fold. All candidates share
        # this first stage; only the regression and sizing settings vary.
        stage = SectorDriftModel().fit_effects(train_frame.drop(columns="returns"))
        train_features = stage.features(train_frame.drop(columns="returns"))
        valid_features = stage.features(valid_frame.drop(columns="returns"))
        for j, config in enumerate(configs):
            model = SectorDriftModel(config).fit_regression(train_features, train_frame.returns)
            positions[folds.to_numpy() == fold, j] = model.predict_features(valid_features)
            forecasts[folds.to_numpy() == fold, j] = model.predict_features(valid_features, expected_returns=True)
        print(f"Development fold {fold + 1}/5 finished ({time.monotonic() - started:.1f}s)", flush=True)
    records = []
    for j, config in enumerate(configs):
        record = {"candidate": j, **asdict(config), **metrics(development.returns, positions[:, j], forecasts[:, j])}
        record.update({f"fold_{fold}_sharpe": sharpe(development.returns.to_numpy()[folds == fold] * positions[folds == fold, j])
                       for fold in sorted(folds.unique())})
        records.append(record)
    scores = pd.DataFrame(records).sort_values("sharpe", ascending=False, kind="stable")
    scores.to_csv(reports / "cv_results.csv", index=False)
    best = int(scores.iloc[0].candidate)
    selected = configs[best]
    write_json(reports / "selected_config.json", asdict(selected))
    oof = pd.DataFrame({"returns": development.returns, "fold": folds, "pred": positions[:, best],
                        "expected_return": forecasts[:, best]}, index=development.index)
    oof.to_csv(reports / "development_oof_predictions.csv")
    scale = float(np.mean(np.abs(positions[:, best])))
    if scale <= 0:
        raise RuntimeError("Selected model has no exposure.")
    write_json(reports / "position_scale.json", {"mean_absolute_development_oof_position": scale})
    print(f"Selected {asdict(selected)}; development OOF Sharpe {scores.iloc[0].sharpe:.4f}", flush=True)
    model = SectorDriftModel(selected).fit(development)
    if set(model.fit_sessions_) & set(holdout.index) or set(model.effect_fit_sessions_) & set(holdout.index):
        raise RuntimeError("Holdout sessions entered training.")
    model.save(artifacts / "validation.joblib")
    write_json(reports / "model_details.json", model.details())
    write_json(reports / "environment.json", {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
    })
    # The holdout is evaluated only after the configuration and checkpoint exist.
    return evaluate(data_dir, output_dir)


def compare_holdout(holdout, predictions):
    rows = [{"model": "sector_drift_model", **metrics(holdout.returns, predictions.pred, predictions.expected_return)}]
    for name, position in (("constant_long", np.ones(len(holdout))),
                           ("three_bar_momentum", [row[-1] / row[-4] - 1 for row in holdout.close])):
        rows.append({"model": name, **metrics(holdout.returns, position)})
    # Existing saved baselines use these same development/holdout IDs.
    for name in ("sentiment_ridge", "magnitude_ridge", "lightgbm"):
        path = WORKSPACE / "reports" / f"{name}_holdout_predictions.csv"
        if not path.exists():
            continue
        saved = pd.read_csv(path, index_col="session").reindex(holdout.index)
        if not np.allclose(saved.returns, holdout.returns, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Stored {name} baseline uses different labels or sessions.")
        rows.append({"model": name, **metrics(holdout.returns, saved.pred)})
    return pd.DataFrame(rows)


def uncertainty(returns, positions, *, seed=42, replicates=2000):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(returns), np.asarray(positions)
    pnl = y * p
    boots = [sharpe(pnl[rng.integers(0, len(pnl), len(pnl))]) for _ in range(replicates)]
    null = [sharpe(p * rng.permutation(y)) for _ in range(200)]
    return {"bootstrap_sharpe_95pct": np.percentile(boots, [2.5, 97.5]).tolist(),
            "shuffled_target_sharpe_95pct": np.percentile(null, [2.5, 97.5]).tolist(),
            "bootstrap_replicates": replicates, "seed": seed,
            "assumption": "Synthetic sessions treated as independent; excludes model-selection uncertainty"}


def evaluate(data_dir=DEFAULT_DATA, output_dir=ROOT):
    output_dir = Path(output_dir)
    reports = output_dir / "reports"
    development, holdout, _ = load_split(load_sessions(data_dir))
    model = joblib.load(output_dir / "artifacts" / "validation.joblib")
    if set(model.fit_sessions_) != set(development.index) or set(model.effect_fit_sessions_) != set(development.index):
        raise ValueError("Evaluation requires the checkpoint fitted on exactly the development sessions.")
    predictions = prediction_frame(holdout, model)
    oof = pd.read_csv(reports / "development_oof_predictions.csv", index_col="session").reindex(development.index)
    scale = json.loads((reports / "position_scale.json").read_text())["mean_absolute_development_oof_position"]
    predictions["normalized_position"] = predictions.pred / scale
    predictions["gross_pnl"] = predictions.normalized_position * predictions.returns
    predictions.to_csv(reports / "holdout_predictions.csv")
    costs = []
    for bps in (0, 1, 2, 5, 10):
        net_pnl = predictions.gross_pnl - predictions.normalized_position.abs() * bps / 1e4
        costs.append({"round_trip_cost_bps": bps, "net_sharpe": sharpe(net_pnl),
                      "net_return_bps_per_unit_exposure": float(1e4 * net_pnl.sum() / predictions.normalized_position.abs().sum())})
    pd.DataFrame(costs).to_csv(reports / "cost_sensitivity.csv", index=False)
    comparison = compare_holdout(holdout, predictions)
    comparison.to_csv(reports / "comparison.csv", index=False)
    result = {"selected_config": asdict(model.config),
              "development_selected_parameter_oof": metrics(oof.returns, oof.pred, oof.expected_return),
              "holdout": metrics(predictions.returns, predictions.pred, predictions.expected_return),
              "uncertainty": uncertainty(predictions.returns, predictions.pred),
              "position_units": "Relative positions, not fractional-return forecasts or basis points",
              "sharpe_convention": "sqrt(252) * mean(session PnL) / sample_std(session PnL), challenge convention",
              "selection_caveat": "OOF selected on these same folds; holdout used previously by other workspace experiments",
              "cost_assumption": "Illustrative round-trip bps per unit absolute position; excludes impact and financing"}
    write_json(reports / "metrics.json", result)
    plot_results(oof, predictions, comparison, costs, scale, reports)
    print(comparison[["model", "sessions", "sharpe", "gross_return_bps_per_unit_exposure"]].to_string(index=False), flush=True)
    print(f"Results: {reports / 'metrics.json'}", flush=True)
    return result


def plot_results(oof, holdout, comparison, costs, scale, reports):
    cache = reports.parent / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for frame, label, color in ((oof, "Development OOF", "#347a9c"), (holdout, "Holdout", "#b75e32")):
        pnl = frame.pred * frame.returns / scale
        axes[0, 0].plot(np.arange(1, len(frame) + 1), pnl.cumsum(), label=label, color=color)
    axes[0, 0].set(title="Cumulative gross PnL (independent sessions)", xlabel="Session count in ID order",
                   ylabel="PnL / mean absolute development OOF position")
    axes[0, 0].legend(frameon=False)
    ordered = comparison.sort_values("sharpe")
    axes[0, 1].barh(ordered.model, ordered.sharpe, color=["#b75e32" if x == "sector_drift_model" else "#347a9c" for x in ordered.model])
    axes[0, 1].set(title="Same 2,000-session holdout", xlabel="Challenge Sharpe (before costs)")
    deciles = holdout.assign(decile=pd.qcut(holdout.pred, 10, labels=False, duplicates="drop")).groupby("decile").returns.mean()
    axes[1, 0].plot(deciles.index + 1, deciles * 1e4, marker="o", color="#347a9c")
    axes[1, 0].axhline(0, color="gray", linewidth=0.7)
    axes[1, 0].set(title="Realized return by position decile", xlabel="Decile (short to long)", ylabel="Mean target return (bps)")
    axes[1, 1].plot([x["round_trip_cost_bps"] for x in costs], [x["net_sharpe"] for x in costs], marker="o", color="#b75e32")
    axes[1, 1].axhline(0, color="gray", linewidth=0.7)
    axes[1, 1].set(title="Illustrative transaction costs", xlabel="Round-trip bps / absolute position", ylabel="Net challenge Sharpe")
    fig.savefig(reports / "backtest.png", dpi=160)
    plt.close(fig)


def export_oos(data_dir=DEFAULT_DATA, output_dir=ROOT):
    """Refit the selected configuration on all labels, separately from validation."""
    output_dir = Path(output_dir)
    config = ModelConfig(**json.loads((output_dir / "reports" / "selected_config.json").read_text()))
    model = SectorDriftModel(config).fit(load_sessions(data_dir))
    model.save(output_dir / "artifacts" / "final.joblib")
    frame = load_sessions(data_dir, oos=True)
    features = model.features(frame)
    positions = model.predict_features(features)
    if not np.isfinite(positions).all():
        raise RuntimeError("Nonfinite OOS positions.")
    pd.DataFrame({"headline_id": frame.index, "pred": positions}).to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame({"session": frame.index, "expected_return": model.predict_features(features, expected_returns=True)}).to_csv(output_dir / "expected_returns.csv", index=False)
    print(f"Exported {len(frame)} OOS positions to {output_dir / 'predictions.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "export"), nargs="?", default="train")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate, "export": export_oos}[args.command](args.data_dir, args.output_dir)
