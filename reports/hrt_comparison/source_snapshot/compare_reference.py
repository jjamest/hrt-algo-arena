"""Evaluate frozen hrt-algo-arena sources on the primary project's exact splits."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import sessions
import model
from improved_model import JointDriftModel

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "hrt_comparison"
sessions._DATA_DIR = ROOT / "hrt-algo-arena"


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    assert len(y) == len(p) and np.isfinite(p).all()
    pnl = y * p
    return {"sessions": len(y), "sharpe": float(np.sqrt(252) * pnl.mean() / pnl.std(ddof=1)), "correlation": float(np.corrcoef(y, p)[0, 1]), "mean_absolute_position": float(np.abs(p).mean())}


def predict(fitted, frame):
    callback = fitted.predictor()
    return np.fromiter((callback(row) for _, row in frame.iterrows()), dtype=float, count=len(frame))


def main():
    full = sessions.get_ins_data()
    assignments = pd.read_csv(ROOT / "data" / "backtest" / "cv_folds.csv").set_index("session")
    development = full.loc[assignments.index]
    holdout = full.loc[pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet").index]
    np.testing.assert_allclose(development.returns, assignments.returns, rtol=0, atol=1e-15)
    assert set(development.index).isdisjoint(holdout.index)
    report = {}
    for name, constructor in (("hrt_final", model.FinalModel), ("hrt_joint", JointDriftModel)):
        oof = pd.Series(index=development.index, dtype=float)
        fold_rows = []
        for fold in sorted(assignments.fold.unique()):
            train_ids = assignments.index[assignments.fold != fold].to_numpy()
            validation_ids = assignments.index[assignments.fold == fold].to_numpy()
            print(f"{name}: fitting fold {fold + 1}/5 on {len(train_ids)} sessions.", flush=True)
            fitted = constructor().fit(train_ids)
            if hasattr(fitted, "fit_sessions_"):
                np.testing.assert_array_equal(np.sort(fitted.fit_sessions_), np.sort(train_ids))
            pred = predict(fitted, development.loc[validation_ids])
            oof.loc[validation_ids] = pred
            result = metrics(development.loc[validation_ids].returns, pred)
            fold_rows.append({"fold": int(fold), **result})
            print(f"{name}: fold {fold + 1} validation Sharpe {result['sharpe']:.3f}.", flush=True)
        development[["returns"]].assign(pred=oof).join(assignments[["fold"]]).to_csv(OUT / f"{name}_cv_predictions.csv")
        pd.DataFrame(fold_rows).to_csv(OUT / f"{name}_fold_scores.csv", index=False)
        print(f"{name}: fitting the development-only checkpoint for train/holdout comparison.", flush=True)
        fitted = constructor().fit(development.index.to_numpy())
        train_pred, holdout_pred = predict(fitted, development), predict(fitted, holdout)
        development[["returns"]].assign(pred=train_pred).to_csv(OUT / f"{name}_train_predictions.csv")
        holdout[["returns"]].assign(pred=holdout_pred).to_csv(OUT / f"{name}_holdout_predictions.csv")
        report[name] = {
            "train": metrics(development.returns, train_pred),
            "oof": metrics(development.returns, oof),
            "mean_fold_sharpe": float(np.mean([row["sharpe"] for row in fold_rows])),
            "holdout": metrics(holdout.returns, holdout_pred),
            "effects": len(fitted.eff),
            "prediction_kind": "Risk-adjusted position score; forecast MSE is not comparable to fractional-return models.",
            "training_data": "Only training-session IDs; their complete 100-bar paths and headlines may be used to estimate effects.",
            "inference_data": "Only bars/headlines 0--49. Same development/holdout and development folds as the primary project.",
            "settings": {key: value for key, value in vars(fitted).items() if isinstance(value, (str, bool, int, float))},
        }
        (OUT / f"{name}_metrics.json").write_text(json.dumps(report[name], indent=2) + "\n")
        print(f"{name}: train={report[name]['train']['sharpe']:.3f}; OOF={report[name]['oof']['sharpe']:.3f}; holdout={report[name]['holdout']['sharpe']:.3f}.", flush=True)
        (OUT / "reference_results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
