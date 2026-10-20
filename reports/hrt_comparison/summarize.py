"""Assemble the same-split HRT comparison and LightGBM capacity diagnosis."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main():
    current = json.loads((OUT / "current_results.json").read_text())
    reference = json.loads((OUT / "reference_results.json").read_text())
    assert {"hrt_final", "hrt_joint"}.issubset(reference)
    results = {**current, **reference}
    rows = []
    for name, values in results.items():
        assert values["train"]["sessions"] == values["oof"]["sessions"] == 8000
        assert values["holdout"]["sessions"] == 2000
        train, oof, holdout = (values[key]["sharpe"] for key in ("train", "oof", "holdout"))
        rows.append({"model": name, "train_sharpe": train, "oof_sharpe": oof, "holdout_sharpe": holdout, "train_minus_oof": train - oof})
    comparison = pd.DataFrame(rows).set_index("model")
    comparison.to_csv(OUT / "same_split_comparison.csv")
    capacity = pd.read_csv(OUT / "lightgbm_capacity_summary.csv")
    identity = {}
    for name in ("ins_bars.parquet", "ins_headlines.parquet", "ins_returns.parquet", "oos_bars.parquet", "oos_headlines.parquet"):
        primary = hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()
        hrt = hashlib.sha256((ROOT / "hrt-algo-arena" / name).read_bytes()).hexdigest()
        assert primary == hrt
        identity[name] = {"primary_sha256": primary, "reference_sha256": hrt, "match": True}
    (OUT / "data_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    sources = json.loads((OUT / "source_manifest.json").read_text())
    changed = [name for name, fingerprint in sources.items() if hashlib.sha256((ROOT / "hrt-algo-arena" / name).read_bytes()).hexdigest() != fingerprint]
    (OUT / "comparison_metadata.json").write_text(json.dumps({
        "development_sessions": 8000, "holdout_sessions": 2000, "fold_count": 5,
        "fold_file": str(ROOT / "data/backtest/cv_folds.csv"),
        "reference_sources": "Frozen copies under source_snapshot; source_manifest.json records exact hashes.",
        "reference_files_changed_after_snapshot": changed,
        "reference_effect_learning": "May use all 100 bars of training sessions; held-out sessions are excluded from fitting.",
        "reference_prediction": "Only observed bars and news 0--49, with risk-adjusted position sizing.",
        "capacity_experiment": "Development CV only; no candidate was selected using the 2,000-session holdout, and default models/submissions were not changed.",
        "prediction_units": "Current models predict fractional returns; HRT models return risk-adjusted positions. Compare Sharpe, not forecast MSE across the two kinds.",
    }, indent=2) + "\n")

    display = comparison.loc[["lightgbm", "sentiment_ridge", "hrt_final", "hrt_joint"]]
    names = {"lightgbm": "Current LightGBM", "sentiment_ridge": "Current sentiment ridge", "hrt_final": "HRT FinalModel (checked-in model)", "hrt_joint": "HRT JointDriftModel (experimental snapshot)"}
    table = ["| Model | Training Sharpe | OOF CV Sharpe | Holdout Sharpe |", "| --- | ---: | ---: | ---: |"]
    for name, row in display.iterrows():
        table.append(f"| {names[name]} | {row.train_sharpe:.3f} | {row.oof_sharpe:.3f} | {row.holdout_sharpe:.3f} |")
    cap_table = ["| Configuration | Mean fold training Sharpe | Mean fold validation Sharpe | Pooled OOF Sharpe |", "| --- | ---: | ---: | ---: |"]
    for row in capacity.itertuples():
        cap_table.append(f"| {row.configuration} | {row.mean_train_sharpe:.3f} | {row.mean_validation_sharpe:.3f} | {row.pooled_oof_sharpe:.3f} |")
    live_note = ""
    if changed:
        live_note = "\nThe reference workspace was edited during this run (" + ", ".join(changed) + "). These scores use the captured source snapshot, not any subsequent revision. The experimental JointDriftModel snapshot uses offset=1.0; the live file may use different defaults.\n"
    text = """# HRT comparison and LightGBM overfitting diagnosis

The measurements show a clear LightGBM generalization gap. The structured HRT model generalizes better on the same sessions and folds.

All five Parquet input files match byte-for-byte between projects. Training is on sessions 1000–8999; the reserved holdout is 9000–10999. The exact saved five-fold assignments are reused. Each reference model is refitted separately inside every development fold, then fitted on all 8,000 development sessions for the train/holdout scores. Scores below use the same annualized Sharpe formula. OOF scores pool all 8,000 validation predictions.

""" + "\n".join(table) + """

The notebook's earlier LightGBM score of 3.589 combines 8,000 fitted development sessions and 2,000 holdout sessions. It is an optimistic descriptive backtest, not an out-of-sample score. The pure development training score is 3.781, versus pooled OOF 2.726 and holdout 2.794.

## Controlled LightGBM capacity check

This experiment uses development cross-validation only. The tree-count curve holds 13 features, seven leaves, learning rate 0.04, minimum child samples 100, and L2 penalty 20 fixed. Increasing trees improves training Sharpe while validation Sharpe falls. That is direct evidence of fitting training noise.

""" + "\n".join(cap_table) + """

Removing magnitude inputs alone does not fix the problem: the four-feature, 200-tree version has OOF Sharpe 2.715. Stronger regularization (three leaves, depth two, 100 trees, minimum child samples 300, L2 penalty 100) improves OOF to 2.924, still below sentiment ridge's 2.953. These diagnostic alternatives were not used to replace the saved model or submission.

## Why the HRT model is different

- It estimates template-specific price drifts, rather than asking trees to discover the structure from aggregate sentiment and magnitude counts.
- It weights news by the session's dominant sector, reconstructs the price path implied by headlines, and adds residual price level and short-term momentum.
- It blends close-return volatility with an OHLC volatility estimate and uses volatility in position sizing. Our models add volatility as an input, which is a different operation.
- Its effect estimation can use the complete 100-bar paths of training sessions. This is permitted training information; validation and holdout session IDs are excluded. Its predictions still use only bars/news 0–49.
- The experimental joint model pools event families and estimates overlapping headline responses jointly. Its captured configuration is reported separately from the checked-in FinalModel.

Consequently, this is a comparison of complete modeling approaches, not an isolated tree-versus-linear algorithm test. HRT also has different features, training supervision, and position sizing. Its output is a risk-adjusted position score, so comparing raw forecast MSE to our fractional-return predictions would be misleading.
""" + live_note + """
## Practical conclusion

Favor the HRT FinalModel or the simple ridge baseline over the current LightGBM on the available validation evidence. If retaining LightGBM, reduce capacity and select boosting rounds inside cross-validation. A structural news-drift predictor with a small validated residual correction is a more promising direction than growing more trees over the current inputs. The hidden leaderboard returns remain unknown.

No reference source, default model artifact, or submission CSV was changed by this comparison. Detailed predictions, fold scores, source hashes, data hashes, and diagnostic configurations are saved beside this report.
"""
    (OUT / "comparison.md").write_text(text)
    plot(display, capacity, names)
    print(comparison.to_string())


def plot(comparison, capacity, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    positions = np.arange(len(comparison))
    width = 0.25
    for offset, column, label, color in ((-width, "train_sharpe", "Training", "#c47a42"), (0, "oof_sharpe", "Out-of-fold CV", "#176c83"), (width, "holdout_sharpe", "2,000-session holdout", "#348154")):
        bars = axes[0].bar(positions + offset, comparison[column], width, label=label, color=color)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    axes[0].set_xticks(positions, ["LightGBM", "Sentiment\nridge", "HRT\nFinalModel", "HRT joint\nsnapshot"])
    axes[0].set(ylabel="Annualized Sharpe", title="Same sessions, same validation folds", ylim=(0, float(comparison[["train_sharpe", "oof_sharpe", "holdout_sharpe"]].max().max()) + 0.6))
    axes[0].legend(frameon=False, fontsize=8)
    curve = capacity.loc[capacity.configuration.str.match(r"13_features_7_leaves_\d+_trees")].sort_values("trees")
    axes[1].plot(curve.trees, curve.mean_train_sharpe, marker="o", label="Mean fold training", color="#c47a42")
    axes[1].plot(curve.trees, curve.mean_validation_sharpe, marker="o", label="Mean fold validation", color="#176c83")
    axes[1].set(xlabel="Boosting trees (seven leaves per tree)", ylabel="Annualized Sharpe", title="More trees fit training noise")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "overfitting_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
