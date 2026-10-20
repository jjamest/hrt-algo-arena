"""Train sentiment and magnitude ridge/SVR variants, LightGBM, and linear regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from model import MODEL_NAMES
from news_model import performance, sharpe_scorer
from sentiment_model import SentimentMagnitudeFeatures, SentimentNewsFeatures, SentimentReturnModel
from train_model import ROOT, load_sessions, save_backtest_data

COMMON_RIDGE_ALPHA = 0.0001
SUBMISSION_SCALE = 10_000.0  # Fractional returns -> basis-point position units.


def specifications():
    # The user requested the same fixed penalty for both ridge models.
    ridge_parameters = {"ridge__alpha": [COMMON_RIDGE_ALPHA]}
    # Scale targets inside each CV training fold. Default SVR epsilon=0.1 in
    # fractional-return units would dwarf these returns and produce a flat model.
    svr_parameters = {
        "transformedtargetregressor__regressor__C": [0.1, 1.0],
        "transformedtargetregressor__regressor__epsilon": [0.05, 0.15],
    }
    def svr_estimator():
        return make_pipeline(StandardScaler(), TransformedTargetRegressor(
            regressor=SVR(kernel="rbf", gamma="scale", cache_size=256),
            transformer=StandardScaler(),
        ))
    return {
        "sentiment_ridge": (SentimentNewsFeatures(), make_pipeline(StandardScaler(), Ridge(alpha=COMMON_RIDGE_ALPHA)), ridge_parameters),
        "magnitude_ridge": (SentimentMagnitudeFeatures(), make_pipeline(StandardScaler(), Ridge(alpha=COMMON_RIDGE_ALPHA)), ridge_parameters),
        "lightgbm": (
            SentimentMagnitudeFeatures(),
            lgb.LGBMRegressor(objective="regression", learning_rate=0.04, min_child_samples=100, reg_lambda=20, random_state=42, n_jobs=2, verbosity=-1, deterministic=True, force_col_wise=True),
            [{"num_leaves": [7], "n_estimators": [200]}, {"num_leaves": [15], "n_estimators": [250]}, {"num_leaves": [15], "n_estimators": [400]}],
        ),
        "sentiment_svr": (SentimentNewsFeatures(), svr_estimator(), svr_parameters),
        "magnitude_svr": (SentimentMagnitudeFeatures(), svr_estimator(), svr_parameters),
        "sentiment_linear": (SentimentNewsFeatures(), make_pipeline(StandardScaler(), LinearRegression()), {}),
    }


def train_all(output_dir: Path = ROOT, model_names=None) -> dict:
    output_dir = Path(output_dir)
    selected_names = MODEL_NAMES if model_names is None else tuple(model_names)
    if not selected_names or len(set(selected_names)) != len(selected_names) or not set(selected_names).issubset(MODEL_NAMES):
        raise ValueError(f"Choose distinct models from {MODEL_NAMES}.")
    reports, artifacts = output_dir / "reports", output_dir / "artifacts"
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "validation").mkdir(exist_ok=True)
    ins = load_sessions(ROOT / "data", "ins", include_closes=True)
    save_backtest_data(ins, output_dir)
    boundary = int(len(ins) * 0.8)
    development, holdout = ins.iloc[:boundary], ins.iloc[boundary:]
    oos = load_sessions(ROOT / "data", "oos", include_closes=True)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    folds = pd.read_csv(output_dir / "data" / "backtest" / "cv_folds.csv").set_index("session")
    existing = reports / "comparison.json"
    report = json.loads(existing.read_text()) if model_names is not None and existing.exists() else {}
    report["evaluation"] = {
            "development_sessions": len(development), "holdout_sessions": len(holdout),
            "folds": 5, "seed": 42, "selection_metric": "mean development CV Sharpe",
            "decision_bar": 49, "target_bar": 59,
            "timing": "Each headline contributes its remaining 10-bar drift; bar 40 has weight 0.05, bar 49 weight 0.95. Earlier news has zero weight.",
            "holdout_note": "Holdout predictions use development-fitted models saved under artifacts/validation. Submission models are refitted on all 10,000 labelled sessions.",
            "oof_note": "OOF predictions use hyperparameters selected on the same folds, not nested CV. Use the separate holdout for an independent performance estimate.",
            "scope": "Sentiment ridge, SVR, and ordinary linear regression on the same 4 features; magnitude ridge and SVR plus LightGBM on the same 13 features. Both feature sets include pre-decision realized volatility. Company experiments remain separate.",
            "volatility": "Sample standard deviation (ddof=1) of 49 simple close-to-close returns from bars 0--49; per-bar fractional-return units, without annualization. All models include it; no future prices or target returns enter this feature.",
            "linear_regression": "Ordinary least squares with an intercept and no regularization, using the same four inputs and fold-fitted feature scaling as sentiment ridge.",
            "hidden_oos_note": "Hidden submission returns are unavailable; holdout Sharpe does not establish leaderboard performance.",
            "submission_scale": SUBMISSION_SCALE,
            "common_fixed_ridge_alpha": COMMON_RIDGE_ALPHA,
            "svr": "RBF kernel. Feature and target scalers are fitted separately within each CV training fold; predictions are inverse-transformed to fractional returns.",
            "submission_units": "Basis points / proportional position units. Models and backtests retain fractional-return units; positive scaling preserves challenge Sharpe.",
    }
    from data import sessions
    for name, (transformer, estimator, parameters) in specifications().items():
        if name not in selected_names:
            continue
        print(f"Training {name}...", flush=True)
        feature_names = transformer.get_feature_names_out()
        # Fixed rules/time weights learn nothing from labels, so precompute once.
        x_dev, x_holdout = transformer.transform(development), transformer.transform(holdout)
        search = GridSearchCV(estimator, parameters, scoring={"sharpe": sharpe_scorer, "neg_mse": "neg_mean_squared_error"}, refit="sharpe", cv=cv, n_jobs=1, error_score="raise")
        search.fit(x_dev, development.returns)
        selected = search.best_estimator_
        holdout_pred = selected.predict(x_holdout)
        holdout_frame = holdout[["returns"]].assign(pred=holdout_pred)
        holdout_frame.to_csv(reports / f"{name}_holdout_predictions.csv")
        validation_model = SentimentReturnModel(Pipeline([("features", transformer), ("regression", selected)]))
        joblib.dump(validation_model, artifacts / "validation" / f"{name}.joblib")
        oof = cross_val_predict(clone(selected), x_dev, development.returns, cv=cv, n_jobs=1)
        development[["returns"]].assign(pred=oof).join(folds[["fold"]]).to_csv(reports / f"{name}_cv_predictions.csv")
        for split, raw, values in (("development", development, x_dev), ("holdout", holdout, x_holdout)):
            pd.DataFrame(values, index=raw.index, columns=feature_names).assign(returns=raw.returns).to_parquet(output_dir / "data" / "backtest" / f"{split}_{name}_features.parquet")
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results[["params", "mean_test_sharpe", "std_test_sharpe", "mean_test_neg_mse", "rank_test_sharpe"]].sort_values("rank_test_sharpe").to_csv(reports / f"{name}_cv_results.csv", index=False)
        all_features = np.concatenate([x_dev, x_holdout])
        final_estimator = clone(selected).fit(all_features, ins.returns)
        model = SentimentReturnModel(Pipeline([("features", clone(transformer)), ("regression", final_estimator)]))
        joblib.dump(model, artifacts / f"{name}.joblib")
        pred = model.predict(oos)
        if not np.isfinite(pred).all():
            raise ValueError(f"{name} emitted nonfinite predictions.")
        pd.DataFrame({"headline_id": oos.index, "pred": pred}).to_csv(output_dir / f"predictions_{name}_returns.csv", index=False)
        sessions.write_submission(prediction_df=oos.assign(pred=pred * SUBMISSION_SCALE), path=output_dir / f"predictions_{name}.csv")
        if name == "sentiment_ridge":
            shutil.copyfile(output_dir / f"predictions_{name}.csv", output_dir / "predictions.csv")
        report[name] = {
            "feature_count": len(feature_names), "features": feature_names.tolist(),
            "selected_params": search.best_params_, "cv_selection_sharpe": float(search.best_score_),
            "development_selected_parameter_oof": performance(development.returns, oof),
            "holdout": performance(holdout.returns, holdout_pred), "submission_sessions": len(oos),
            "lightgbm_version": lgb.__version__ if name == "lightgbm" else None,
            "submission_scale": SUBMISSION_SCALE, "submission_units": "basis_points",
        }
        (reports / f"{name}_metrics.json").write_text(json.dumps(report[name], indent=2, allow_nan=False) + "\n")
        (reports / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if name.endswith(("_ridge", "_linear")):
            linear = final_estimator.steps[-1][1]
            scaler = final_estimator.named_steps["standardscaler"]
            pd.DataFrame({"feature": feature_names, "coefficient_standardized": linear.coef_, "coefficient_raw": linear.coef_ / scaler.scale_}).to_csv(reports / f"{name}_coefficients.csv", index=False)
        elif name == "lightgbm":
            pd.DataFrame({"feature": feature_names, "gain": final_estimator.booster_.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False).to_csv(reports / "lightgbm_feature_importance.csv", index=False)
        else:
            target_regressor = final_estimator.named_steps["transformedtargetregressor"]
            details = {
                "kernel": target_regressor.regressor_.kernel,
                "C": target_regressor.regressor_.C,
                "epsilon_in_training_target_standard_deviations": target_regressor.regressor_.epsilon,
                "support_vectors": len(target_regressor.regressor_.support_),
                "training_target_std": float(target_regressor.transformer_.scale_[0]),
            }
            (reports / f"{name}_details.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"READY: artifacts/{name}.joblib, predictions_{name}.csv; holdout Sharpe {report[name]['holdout']['sharpe']:.3f}", flush=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    comparison = pd.DataFrame([{"model": name, "alpha": report[name]["selected_params"].get("ridge__alpha"), "cv_sharpe": report[name]["cv_selection_sharpe"], "holdout_sharpe": report[name]["holdout"]["sharpe"], "holdout_correlation": report[name]["holdout"]["correlation"], "holdout_mse": report[name]["holdout"]["mse"], "feature_count": report[name]["feature_count"]} for name in MODEL_NAMES if name in report]).set_index("model")
    comparison.to_csv(reports / "comparison.csv")
    plot_comparison(output_dir)
    print(comparison.to_string(), flush=True)
    return report


def plot_comparison(output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    labels = ("Sentiment ridge", "Sentiment + magnitude ridge", "LightGBM", "Sentiment SVR", "Sentiment + magnitude SVR", "Sentiment linear regression")
    colors = ("#176c83", "#b85c38", "#6c5691", "#31824c", "#b68115", "#9c3b79")
    for name, label, color in zip(MODEL_NAMES, labels, colors):
        if not (output_dir / "reports" / f"{name}_holdout_predictions.csv").exists():
            continue
        data = pd.read_csv(output_dir / "reports" / f"{name}_holdout_predictions.csv")
        pnl = data.returns * data.pred
        axes[0].plot(np.arange(1, len(data) + 1), (pnl / data.pred.abs().mean()).cumsum(), label=label, color=color)
        deciles = data.assign(decile=pd.qcut(data.pred, 10, labels=False, duplicates="drop")).groupby("decile").returns.mean()
        axes[1].plot(deciles.index + 1, 100 * deciles, marker="o", label=label, color=color)
    axes[0].set(title="Reserved 2,000-session holdout", xlabel="Independent sessions (session-ID order)", ylabel="Cumulative PnL / mean absolute position")
    axes[1].set(title="Realized return by prediction decile", xlabel="Prediction decile (low to high)", ylabel="Mean market-adjusted 10-bar return (%)")
    axes[1].axhline(0, color="gray", linewidth=0.7)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output_dir / "reports" / "model_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="Train only these models and preserve other saved results.")
    train_all(model_names=parser.parse_args().models)
