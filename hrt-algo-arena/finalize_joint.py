"""Evaluate and export the joint-drift candidate; keep upstream files intact."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import model
import sessions
from improved_model import JointDriftModel

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "joint_drift"
PARAMETERS = dict(offset=0.5, raw_intercept=True, momentum_lags=(3,))


def sharpe(pnl):
    pnl = np.asarray(pnl)
    std = pnl.std(ddof=1)
    return float(np.sqrt(252) * pnl.mean() / std) if std else 0.0


def metrics(frame):
    pnl = frame.pred * frame.returns
    unit_pnl = pnl / frame.pred.abs().mean()
    cumulative = np.r_[0.0, unit_pnl.cumsum()]
    return dict(sessions=len(frame), sharpe=sharpe(pnl),
                correlation=float(frame.pred.corr(frame.returns)),
                pnl_std_per_mean_absolute_position=float(unit_pnl.std(ddof=1)),
                max_drawdown_per_mean_absolute_position=float(
                    np.max(np.maximum.accumulate(cumulative) - cumulative)))


def paired_interval(first, second, seed=42, repeats=2000):
    a = np.asarray(first.pred * first.returns)
    b = np.asarray(second.pred * second.returns)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repeats):
        ix = rng.integers(0, len(a), len(a))
        differences.append(sharpe(b[ix]) - sharpe(a[ix]))
    return np.percentile(differences, [2.5, 97.5]).tolist()


def development_cv(development, seeds, reuse=False):
    records = []
    cv_dir = REPORTS / "cv"
    cv_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        paths = {name: cv_dir / f"{name}_seed{seed}.csv" for name in ("original", "joint")}
        if not reuse:
            out = {name: np.zeros(len(development)) for name in paths}
            fold_id = np.zeros(len(development), dtype=int)
            for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=seed).split(development)):
                train, valid = development.iloc[tr], development.iloc[va]
                original = model.FinalModel().fit(train.index)
                candidate = JointDriftModel(**PARAMETERS).fit(train.index)
                out["original"][va] = valid.apply(original.predict, axis=1)
                out["joint"][va] = candidate.predict_frame(valid)
                fold_id[va] = fold
                print(f"Development seed {seed}, fold {fold + 1}/5", flush=True)
            for name, path in paths.items():
                development[["returns"]].assign(pred=out[name], fold=fold_id).to_csv(path)
        frames = {}
        for name, path in paths.items():
            frame = pd.read_csv(path, index_col="session")
            if not frame.index.equals(development.index):
                raise ValueError("Cached CV sessions do not match development.")
            np.testing.assert_allclose(frame.returns, development.returns, rtol=1e-12)
            if not np.isfinite(frame.pred).all():
                raise ValueError("Nonfinite development prediction.")
            frames[name] = frame
            records.append(dict(seed=seed, model=name, **metrics(frame)))
        print(f"Seed {seed}: original {metrics(frames['original'])['sharpe']:.4f}; "
              f"joint {metrics(frames['joint'])['sharpe']:.4f}", flush=True)
    pd.DataFrame(records).to_csv(REPORTS / "development_comparison.csv", index=False)
    return records


def finalize(seeds=(42, 2026), reuse=False):
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = sessions.get_ins_data()
    development, holdout = data.iloc[:8000], data.iloc[8000:]
    # Record the chosen configuration before looking at the reserved labels.
    (REPORTS / "selected_parameters.json").write_text(json.dumps(PARAMETERS, indent=2) + "\n")
    cv = development_cv(development, seeds, reuse=reuse)
    validation_dir = ROOT / "artifacts" / "joint_validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    fits = {"original": model.FinalModel().fit(development.index),
            "joint": JointDriftModel(**PARAMETERS).fit(development.index)}
    evaluated = {}
    for name, fitted in fits.items():
        pred = holdout.drop(columns="returns").apply(fitted.predict, axis=1)
        evaluated[name] = holdout[["returns"]].assign(pred=pred)
        evaluated[name].to_csv(REPORTS / f"{name}_holdout_predictions.csv")
        joblib.dump(fitted, validation_dir / f"{name}.joblib")
        print(f"Holdout {name}: {metrics(evaluated[name])}", flush=True)
    report = {
        "parameters_selected_on_development": PARAMETERS,
        "development_cv": cv,
        "holdout": {name: metrics(frame) for name, frame in evaluated.items()},
        "holdout_sharpe_difference_95pct_paired_bootstrap": paired_interval(
            evaluated["original"], evaluated["joint"]),
        "notes": [
            "Development OOF scores are used for model selection, not nested CV estimates.",
            "Holdout IDs 9000--10999 were withheld from fitting and selection in this run. "
            "These sessions were used in earlier workspace research; this is not a new untouched test set.",
            "Training effects use all bars of training sessions only. Prediction uses bars 0--49 only.",
            "Predictions are proportional positions, not calibrated fractional-return forecasts.",
            "Hidden out-of-sample returns are unavailable; leaderboard performance is unknown.",
        ],
    }
    for power, label in ((0.0, "no_inverse_risk_sizing"), (1.0, "flat_volatility_units")):
        fitted = fits["joint"]
        fitted.vol_power = power
        frame = holdout[["returns"]].assign(pred=holdout.apply(fitted.predict, axis=1))
        report[label] = metrics(frame)
    fits["joint"].vol_power = PARAMETERS.get("vol_power", 2.0)
    final = JointDriftModel(**PARAMETERS).fit(data.index)
    artifact = ROOT / "artifacts" / "joint_drift.joblib"
    joblib.dump(final, artifact)
    oos = sessions.get_oos_data()
    prediction = final.predict_frame(oos)
    if len(prediction) != 10000 or not np.isfinite(prediction).all():
        raise ValueError("Expected 10,000 finite OOS positions.")
    submission = ROOT / "predictions_joint_drift.csv"
    sessions.write_submission(prediction_df=oos.assign(pred=prediction), path=submission)
    report["submission_rows"] = len(prediction)
    report["submission_sha256"] = hashlib.sha256(submission.read_bytes()).hexdigest()
    report["source_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ("model.py", "improved_model.py", "finalize_joint.py")}
    (REPORTS / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pd.Series(final.eff, name="normalized_10_bar_effect").rename_axis("event_family").to_csv(REPORTS / "effects.csv")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026])
    parser.add_argument("--reuse-development", action="store_true",
                        help="Use the explicitly saved development predictions instead of refitting CV.")
    args = parser.parse_args()
    finalize(args.seeds, reuse=args.reuse_development)
