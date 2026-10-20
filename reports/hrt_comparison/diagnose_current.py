"""Measure existing models' generalization gaps and a development-only capacity curve."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.base import clone

from model import MODEL_NAMES, load_model

OUT = ROOT / "reports" / "hrt_comparison"


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    assert len(y) == len(pred) and np.isfinite(pred).all()
    pnl = y * pred
    return {"sessions": len(y), "sharpe": float(np.sqrt(252) * pnl.mean() / pnl.std(ddof=1)), "mse": float(np.mean((y - pred) ** 2)), "correlation": float(np.corrcoef(y, pred)[0, 1])}


def main():
    data = ROOT / "data" / "backtest"
    development = pd.read_parquet(data / "development.parquet")
    holdout = pd.read_parquet(data / "holdout.parquet")
    report = {}
    for name in MODEL_NAMES:
        fitted = load_model(name, validation=True)
        train_pred = fitted.predict(development.drop(columns="returns"))
        holdout_pred = fitted.predict(holdout.drop(columns="returns"))
        oof = pd.read_csv(ROOT / "reports" / f"{name}_cv_predictions.csv").set_index("session").loc[development.index]
        np.testing.assert_allclose(oof.returns, development.returns, atol=1e-15)
        saved_holdout = pd.read_csv(ROOT / "reports" / f"{name}_holdout_predictions.csv").set_index("session").loc[holdout.index]
        np.testing.assert_allclose(holdout_pred, saved_holdout.pred, atol=1e-12)
        report[name] = {"train": metrics(development.returns, train_pred), "oof": metrics(development.returns, oof.pred), "holdout": metrics(holdout.returns, holdout_pred)}
        development[["returns"]].assign(pred=train_pred).to_csv(OUT / f"{name}_train_predictions.csv")
        print(f"{name}: train={report[name]['train']['sharpe']:.3f}; OOF={report[name]['oof']['sharpe']:.3f}; holdout={report[name]['holdout']['sharpe']:.3f}.", flush=True)
    (OUT / "current_results.json").write_text(json.dumps(report, indent=2) + "\n")

    matrix = pd.read_parquet(data / "development_lightgbm_features.parquet").drop(columns="returns")
    labels = development.returns.to_numpy()
    assignments = pd.read_csv(data / "cv_folds.csv").set_index("session").loc[development.index, "fold"].to_numpy()
    base = load_model("lightgbm", validation=True).pipeline.named_steps["regression"]
    four_columns = ["remaining_drift__good__count", "remaining_drift__bad__count", "remaining_drift__neutral__count", "realized_volatility__bars_0_49"]
    configurations = [(f"13_features_7_leaves_{trees}_trees", list(matrix.columns), {"num_leaves": 7, "n_estimators": trees}) for trees in (25, 50, 100, 200, 400)]
    configurations += [
        ("4_features_same_200_trees", four_columns, {"num_leaves": 7, "n_estimators": 200}),
        ("13_features_shallow_regularized", list(matrix.columns), {"num_leaves": 3, "max_depth": 2, "n_estimators": 100, "min_child_samples": 300, "reg_lambda": 100}),
    ]
    details, summary = [], []
    for name, columns, parameters in configurations:
        print(f"Development-only capacity check: {name}.", flush=True)
        x = matrix[columns].to_numpy()
        oof = np.empty(len(labels))
        folds = []
        for fold in sorted(set(assignments)):
            training, validation = assignments != fold, assignments == fold
            fitted = clone(base).set_params(**parameters).fit(x[training], labels[training])
            train_metrics = metrics(labels[training], fitted.predict(x[training]))
            pred = fitted.predict(x[validation])
            oof[validation] = pred
            val_metrics = metrics(labels[validation], pred)
            row = {"configuration": name, "fold": int(fold), "feature_count": len(columns), "trees": parameters["n_estimators"], "leaves": parameters["num_leaves"], "train_sharpe": train_metrics["sharpe"], "validation_sharpe": val_metrics["sharpe"], "train_mse": train_metrics["mse"], "validation_mse": val_metrics["mse"]}
            folds.append(row)
            details.append(row)
        summary.append({"configuration": name, "feature_count": len(columns), "trees": parameters["n_estimators"], "leaves": parameters["num_leaves"], "mean_train_sharpe": float(np.mean([r["train_sharpe"] for r in folds])), "mean_validation_sharpe": float(np.mean([r["validation_sharpe"] for r in folds])), "pooled_oof_sharpe": metrics(labels, oof)["sharpe"], "mean_train_mse": float(np.mean([r["train_mse"] for r in folds])), "mean_validation_mse": float(np.mean([r["validation_mse"] for r in folds])), "parameters": json.dumps(parameters)})
        pd.DataFrame(details).to_csv(OUT / "lightgbm_capacity_folds.csv", index=False)
        pd.DataFrame(summary).to_csv(OUT / "lightgbm_capacity_summary.csv", index=False)
    print(pd.DataFrame(summary).drop(columns="parameters").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
