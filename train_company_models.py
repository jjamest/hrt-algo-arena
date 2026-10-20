"""Train news-only ridge, company-aware ridge, and company-aware LightGBM."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import joblib
from joblib import Memory
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from company_features import CompanyNewsFeatures, CompanyReturnModel
from news_model import performance, sharpe_scorer
from sentiment_model import SentimentNewsFeatures, SentimentReturnModel
from train_model import ROOT, load_sessions, save_backtest_data, train


def train_all(output_dir: Path = ROOT) -> dict:
    output_dir = Path(output_dir)
    baseline = train(ROOT / "data", output_dir)
    shutil.copyfile(output_dir / "predictions.csv", output_dir / "predictions_news_ridge.csv")
    shutil.copyfile(output_dir / "reports" / "metrics.json", output_dir / "reports" / "news_ridge_metrics.json")
    ins = load_sessions(ROOT / "data", "ins", include_closes=True)
    save_backtest_data(ins, output_dir)
    boundary = int(len(ins) * 0.8)
    development, holdout = ins.iloc[:boundary], ins.iloc[boundary:]
    inputs = ["headlines", "headline_bars", "close"]
    x_dev, x_holdout = development[inputs], holdout[inputs]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    # Cache training-fold transforms across hyperparameters. Relationship estimation
    # stays within each fold; the transformer never sees validation rows in fit().
    memory = Memory(output_dir / ".cache" / "company_cv", verbose=0)
    specifications = {
        "sentiment_ridge": (
            Pipeline([("features", SentimentNewsFeatures()), ("scaler", StandardScaler()), ("regressor", Ridge())]),
            {"regressor__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
        ),
        "company_ridge": (
            Pipeline([("features", CompanyNewsFeatures()), ("scaler", StandardScaler()), ("regressor", Ridge(solver="lsqr", tol=1e-6))], memory=memory),
            {"regressor__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
        ),
        "lightgbm": (
            Pipeline([
                ("features", CompanyNewsFeatures()),
                ("regressor", lgb.LGBMRegressor(objective="regression", learning_rate=0.04, min_child_samples=100, reg_lambda=20.0, random_state=42, n_jobs=2, verbosity=-1, deterministic=True, force_col_wise=True)),
            ], memory=memory),
            [
                {"regressor__num_leaves": [7], "regressor__n_estimators": [200]},
                {"regressor__num_leaves": [15], "regressor__n_estimators": [250]},
                {"regressor__num_leaves": [15], "regressor__n_estimators": [400]},
            ],
        ),
    }
    report = {
        "news_ridge": {
            "selected_params": {"alpha": baseline["metrics"]["selected_alpha"]},
            "holdout": baseline["metrics"]["holdout"],
            "selected_parameter_oof": baseline["metrics"]["development_selected_parameter_oof"],
            "cv_selection_sharpe": baseline["metrics"]["cv"]["best_mean_sharpe"],
            "features": baseline["metrics"]["feature_count"],
        }
    }
    oos = load_sessions(ROOT / "data", "oos")
    from data import sessions
    for name, (pipeline, params) in specifications.items():
        print(f"Selecting {name} hyperparameters on the same 8,000 development sessions.", flush=True)
        search = GridSearchCV(pipeline, params, scoring={"sharpe": sharpe_scorer, "neg_mse": "neg_mean_squared_error"}, refit="sharpe", cv=cv, n_jobs=1, error_score="raise")
        search.fit(x_dev, development.returns)
        print(f"{name}: selected {search.best_params_}; generating saved CV predictions and holdout backtest.", flush=True)
        oof = cross_val_predict(clone(search.best_estimator_), x_dev, development.returns, cv=cv, n_jobs=1)
        oof_frame = development[["returns"]].assign(pred=oof)
        folds = pd.read_csv(output_dir / "data" / "backtest" / "cv_folds.csv").set_index("session")
        oof_frame.join(folds[["fold"]]).to_csv(output_dir / "reports" / f"{name}_cv_predictions.csv")
        holdout_predictions = search.predict(x_holdout)
        holdout[["returns"]].assign(pred=holdout_predictions).to_csv(output_dir / "reports" / f"{name}_holdout_predictions.csv")
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results[["params", "mean_test_sharpe", "std_test_sharpe", "mean_test_neg_mse", "rank_test_sharpe"]].sort_values("rank_test_sharpe").to_csv(output_dir / "reports" / f"{name}_cv_results.csv", index=False)
        features = search.best_estimator_.named_steps["features"]
        names = features.get_feature_names_out()
        # These feature exports use only development-fitted relationships. For CV,
        # use the raw data and pipeline so each fold refits its own relationships.
        holdout_matrix = pd.DataFrame(features.transform(x_holdout), index=holdout.index, columns=names)
        holdout_matrix.assign(returns=holdout.returns).to_parquet(output_dir / "data" / "backtest" / f"holdout_{name}_features.parquet")
        if name != "sentiment_ridge":
            features.association_report().to_csv(output_dir / "reports" / "development_company_associations.csv", index=False)
        report[name] = {
            "selected_params": search.best_params_,
            "cv_selection_sharpe": float(search.best_score_),
            "selected_parameter_oof": performance(development.returns, oof),
            "holdout": performance(holdout.returns, holdout_predictions),
            "features": len(names),
            "relationship_fit_sessions": len(features.fit_sessions_) if name != "sentiment_ridge" else 0,
            "relationship_observations": features.observations_ if name != "sentiment_ridge" else 0,
            "lightgbm_version": lgb.__version__ if name == "lightgbm" else None,
        }
        if name != "sentiment_ridge":
            assert set(features.fit_sessions_).isdisjoint(holdout.index)
        print(f"Refitting {name} on all 10,000 labelled sessions for its submission.", flush=True)
        final_pipeline = clone(search.best_estimator_).fit(ins[inputs], ins.returns)
        final_pipeline.memory = None
        model = SentimentReturnModel(final_pipeline) if name == "sentiment_ridge" else CompanyReturnModel(final_pipeline)
        joblib.dump(model, output_dir / "artifacts" / f"{name}.joblib")
        predictions = model.predict(oos)
        if not np.isfinite(predictions).all():
            raise ValueError(f"{name} emitted nonfinite predictions.")
        sessions.write_submission(prediction_df=oos.assign(pred=predictions), path=output_dir / f"predictions_{name}.csv")
        final_features = final_pipeline.named_steps["features"]
        if name != "sentiment_ridge":
            final_features.association_report().to_csv(output_dir / "reports" / "final_company_associations.csv", index=False)
        regressor = final_pipeline.named_steps["regressor"]
        if name != "lightgbm":
            coefficients = pd.DataFrame({"feature": names, "coefficient_standardized": regressor.coef_})
            coefficients.to_csv(output_dir / "reports" / f"{name}_coefficients.csv", index=False)
        else:
            importance = pd.DataFrame({"feature": names, "gain": regressor.booster_.feature_importance(importance_type="gain"), "split_count": regressor.feature_importances_})
            importance.sort_values("gain", ascending=False).to_csv(output_dir / "reports" / "lightgbm_feature_importance.csv", index=False)

    report["evaluation"] = {
        "development_sessions": len(development), "holdout_sessions": len(holdout),
        "folds": 5, "seed": 42, "selection_metric": "mean development CV Sharpe",
        "company_target_proxy": "Most-mentioned company at bars 0..49; ties go to earliest mention",
        "relationships": "Shrunk source-news-strength vs same-bar session-price-return correlations, learned separately inside each training fold",
        "company_types": "Primary-company sector one-hot, averaged per-headline source-sector one-hot, and relationship-conditioned event features",
        "relationship_caveat": "These are response associations under a heuristic target identity, not direct correlations between two company return series.",
        "oof_note": "OOF predictions use the selected hyperparameters on the same folds used for selection; this is not nested CV. Use the reserved holdout for the independent estimate.",
        "submission_note": "Every submission model is refitted on all labelled sessions. predictions.csv stays the plain news-only ridge submission. Hidden OOS performance is unknown.",
    }
    (output_dir / "reports" / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = [{"model": name, "cv_sharpe": value["cv_selection_sharpe"], "holdout_sharpe": value["holdout"]["sharpe"], "holdout_correlation": value["holdout"]["correlation"], "holdout_mse": value["holdout"]["mse"], "features": value["features"]} for name, value in report.items() if name != "evaluation"]
    comparison = pd.DataFrame(rows).set_index("model")
    comparison.to_csv(output_dir / "reports" / "comparison.csv")
    plot_comparison(output_dir)
    print(comparison.to_string(), flush=True)
    memory.clear(warn=False)
    return report


def plot_comparison(output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {"News ridge": "holdout_predictions.csv", "Company ridge": "company_ridge_holdout_predictions.csv", "Good/bad/neutral ridge": "sentiment_ridge_holdout_predictions.csv", "LightGBM": "lightgbm_holdout_predictions.csv"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    colors = ["#176c83", "#b85c38", "#38815b", "#6c5691"]
    for (name, filename), color in zip(files.items(), colors):
        data = pd.read_csv(output_dir / "reports" / filename)
        pnl = data.returns * data.pred
        axes[0].plot(np.arange(1, len(data) + 1), (pnl / data.pred.abs().mean()).cumsum(), label=name, color=color)
        deciles = data.assign(decile=pd.qcut(data.pred, 10, labels=False, duplicates="drop")).groupby("decile").returns.mean()
        axes[1].plot(deciles.index + 1, 100 * deciles, marker="o", label=name, color=color)
    axes[0].set(title="Reserved holdout: model comparison", xlabel="Independent sessions (session-ID order)", ylabel="Cumulative PnL / mean absolute position")
    axes[1].set(title="Realized return by prediction decile", xlabel="Prediction decile (low to high)", ylabel="Mean market-adjusted 10-bar return (%)")
    axes[1].axhline(0, color="gray", linewidth=0.7)
    for ax in axes:
        ax.legend(frameon=False)
    fig.savefig(output_dir / "reports" / "model_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    train_all()
