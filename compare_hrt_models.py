"""Compare development-only checkpoints with both local HRT models on one holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "reports" / "hrt_comparison"


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hrt_worker(output_dir):
    """A fresh interpreter keeps HRT's bare model/sessions imports isolated."""
    sys.path.insert(0, str(output_dir / "sources"))
    import model as hrt_model
    import improved_model
    import sessions

    sessions._DATA_DIR = ROOT / "hrt-algo-arena"
    manifest = json.loads((output_dir / "manifest.json").read_text())
    train_ids = np.asarray(manifest["training_ids"])
    test_ids = np.asarray(manifest["holdout_ids"])
    frame = sessions.get_ins_data()
    holdout = frame.loc[test_ids]
    reference = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet")
    np.testing.assert_array_equal(holdout.index, reference.index)
    np.testing.assert_array_equal(holdout.returns, reference.returns)
    inputs = holdout.drop(columns="returns")
    assert all(len(values) == 50 for name in ("open", "high", "low", "close") for values in inputs[name])
    assert all(all(0 <= bar <= 49 for bar in bars) for bars in inputs.headline_bars)

    # Enforce training isolation even if a model accidentally omits its ID filter.
    train_frame = frame.loc[train_ids].copy()
    bars = sessions.get_ins_full_bars()
    bars = bars.loc[bars.session.isin(train_ids)].copy()
    news = sessions.get_ins_full_headlines()
    news = news.loc[news.session.isin(train_ids)].copy()
    sessions.get_ins_data = lambda: train_frame.copy()
    sessions.get_ins_full_bars = lambda: bars.copy()
    sessions.get_ins_full_headlines = lambda: news.copy()

    fitted = {}
    for name, estimator in (("hrt_final", hrt_model.FinalModel()),
                            ("hrt_joint_drift", improved_model.JointDriftModel())):
        started = time.monotonic()
        print(f"Fitting {name} on {len(train_ids):,} development sessions...", flush=True)
        estimator.fit(train_ids)
        pred = np.array([estimator.predict(row) for _, row in inputs.iterrows()])
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite predictions from {name}.")
        # A target column must have no effect at prediction time.
        check = inputs.head(20).assign(returns=1e10)
        np.testing.assert_allclose(pred[:20], [estimator.predict(row) for _, row in check.iterrows()], rtol=1e-12, atol=1e-12)
        pd.DataFrame({"returns": holdout.returns, "pred": pred}, index=holdout.index).to_csv(output_dir / f"{name}_holdout_predictions.csv")
        fitted[name] = {
            "class": type(estimator).__name__,
            "parameters": {key: value for key, value in vars(estimator).items() if isinstance(value, (str, int, float, bool))},
            "coefficients": estimator.coef.tolist(),
            "headline_effects": estimator.eff,
            "training_sessions": len(train_ids),
            "holdout_sessions": len(test_ids),
            "elapsed_seconds": time.monotonic() - started,
            "prediction_ignores_target": True,
        }
        print(f"Finished {name} in {fitted[name]['elapsed_seconds']:.1f}s.", flush=True)
        (output_dir / "hrt_fitted_parameters.json").write_text(json.dumps(fitted, indent=2, allow_nan=False) + "\n")


def metrics(returns, pred):
    pnl = returns * pred
    deviation = pnl.std(ddof=1)
    gross = np.abs(pred).mean()
    return {
        "sessions": len(returns),
        "sharpe": float(np.sqrt(252) * pnl.mean() / deviation) if deviation else 0.0,
        "correlation": float(np.corrcoef(returns, pred)[0, 1]) if pred.std() else 0.0,
        "directional_accuracy": float(np.mean(np.sign(pred) == np.sign(returns))),
        "mean_absolute_position": float(gross),
        "mean_pnl_per_unit_average_gross_bp": float(pnl.mean() / gross * 10000) if gross else 0.0,
    }


def paired_bootstrap(returns, predictions, draws=2000, seed=42):
    rng = np.random.default_rng(seed)
    names = list(predictions)
    # Positive rescaling leaves Sharpe unchanged and keeps arithmetic comparable.
    pnl = np.stack([returns * predictions[name] / np.abs(predictions[name]).mean() for name in names])
    samples = np.empty((draws, len(names)))
    for i in range(draws):
        sample = pnl[:, rng.integers(0, len(returns), len(returns))]
        deviation = sample.std(axis=1, ddof=1)
        samples[i] = np.divide(np.sqrt(252) * sample.mean(axis=1), deviation,
                               out=np.zeros(len(names)), where=deviation > 0)
    return names, samples


def plot(output_dir, returns, predictions, comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained", width_ratios=[1.4, 1])
    for name, pred in predictions.items():
        pnl = returns * pred / np.abs(pred).mean()
        axes[0].plot(np.arange(1, len(pnl) + 1), pnl.cumsum(), label=name, linewidth=1.8 if name.startswith("hrt_") else 1.2)
    axes[0].set(title="Common 2,000-session holdout", xlabel="Sessions (session-ID order)", ylabel="Cumulative PnL / mean absolute position")
    axes[0].legend(frameon=False, fontsize=8)
    ordered = comparison.sort_values("sharpe")
    values = ordered.sharpe.to_numpy()
    errors = np.stack([values - ordered.sharpe_ci95_low, ordered.sharpe_ci95_high - values])
    colors = ["#176c83" if name.startswith("hrt_") else "#b85c38" for name in ordered.index]
    axes[1].barh(ordered.index, values, xerr=errors, color=colors, alpha=0.85, capsize=3)
    axes[1].set(title="Sharpe with bootstrap 95% intervals", xlabel="Annualized Sharpe")
    fig.savefig(output_dir / "comparison.png", dpi=160)
    plt.close(fig)


def compare(output_dir=DEFAULT_OUTPUT):
    from model import MODEL_NAMES, load_model

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = output_dir / "sources"
    sources.mkdir(exist_ok=True)
    hrt_dir = ROOT / "hrt-algo-arena"
    hashes = {}
    for name in ("ins_bars.parquet", "ins_headlines.parquet", "ins_returns.parquet"):
        ours, theirs = fingerprint(ROOT / "data" / name), fingerprint(hrt_dir / name)
        if ours != theirs:
            raise ValueError(f"Datasets differ: {name}.")
        hashes[name] = ours
    source_hashes = {}
    for name in ("model.py", "improved_model.py", "classifier.py", "sessions.py"):
        shutil.copy2(hrt_dir / name, sources / name)
        source_hashes[name] = fingerprint(sources / name)
    development = pd.read_parquet(ROOT / "data" / "backtest" / "development.parquet")
    holdout = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet")
    if not development.index.is_unique or not holdout.index.is_unique or len(development.index.intersection(holdout.index)):
        raise ValueError("Development and holdout must contain unique, disjoint sessions.")
    manifest = {
        "training_ids": development.index.tolist(), "holdout_ids": holdout.index.tolist(),
        "dataset_sha256": hashes, "hrt_source_sha256": source_hashes,
        "evaluation": "Same 8,000 training sessions and 2,000 holdout sessions for every model. Existing project models use development-only checkpoints. HRT models use their fixed default parameters, fitted from scratch without holdout access.",
        "prediction_inputs": "Observed OHLC prices and headlines through bar 49; target columns removed.",
        "training_information": "HRT models learn news effects from complete 100-bar paths of training sessions; our models use provided 49-to-59 target returns and pre-decision features. This compares complete strategies, including their different inputs and position sizing.",
        "scoring": "sqrt(252) * mean(prediction * return) / sample_std(prediction * return). PnL curves and mean PnL use unit average absolute position; raw-position MSE is omitted because HRT predictions are sized positions rather than return forecasts.",
        "uncertainty": "2,000 paired session bootstrap resamples, seed 42. Each draw uses identical sampled sessions across models. Assumes independent synthetic sessions.",
        "holdout_note": "This is the existing holdout, which has already been viewed during model development; the comparison is not a new untouched test set.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified identical datasets and disjoint 8,000/2,000 session split.", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--hrt-worker", "--output-dir", str(output_dir)], check=True, cwd=ROOT)

    returns = holdout.returns.to_numpy()
    predictions = {}
    for name in MODEL_NAMES:
        estimator = load_model(name, validation=True)
        predictions[name] = np.asarray(estimator.predict(holdout.drop(columns="returns")))
        saved = pd.read_csv(ROOT / "reports" / f"{name}_holdout_predictions.csv", index_col="session")
        np.testing.assert_allclose(predictions[name], saved.loc[holdout.index, "pred"], rtol=1e-12, atol=1e-12)
    for name in ("hrt_final", "hrt_joint_drift"):
        saved = pd.read_csv(output_dir / f"{name}_holdout_predictions.csv", index_col="session")
        np.testing.assert_array_equal(saved.index, holdout.index)
        np.testing.assert_allclose(saved.returns, returns, atol=1e-15)
        predictions[name] = saved.pred.to_numpy()
    if not all(np.isfinite(pred).all() for pred in predictions.values()):
        raise ValueError("All predictions must be finite.")

    names, bootstraps = paired_bootstrap(returns, predictions)
    result = {name: metrics(returns, pred) for name, pred in predictions.items()}
    linear_index = names.index("sentiment_linear")
    for i, name in enumerate(names):
        interval = np.percentile(bootstraps[:, i], [2.5, 97.5])
        delta = bootstraps[:, i] - bootstraps[:, linear_index]
        result[name].update(sharpe_ci95_low=float(interval[0]), sharpe_ci95_high=float(interval[1]),
                            sharpe_difference_vs_linear=float(result[name]["sharpe"] - result["sentiment_linear"]["sharpe"]),
                            difference_vs_linear_ci95_low=float(np.percentile(delta, 2.5)),
                            difference_vs_linear_ci95_high=float(np.percentile(delta, 97.5)))
    comparison = pd.DataFrame(result).T
    comparison.index.name = "model"
    comparison.to_csv(output_dir / "comparison.csv")
    (output_dir / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pd.DataFrame({"returns": returns, **predictions}, index=holdout.index).to_csv(output_dir / "holdout_predictions.csv", index_label="session")
    plot(output_dir, returns, predictions, comparison)
    print(comparison[["sharpe", "sharpe_ci95_low", "sharpe_ci95_high", "correlation"]].to_string(), flush=True)
    print(f"Saved comparison to {output_dir}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hrt-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.hrt_worker:
        hrt_worker(args.output_dir.resolve())
    else:
        compare(args.output_dir)
