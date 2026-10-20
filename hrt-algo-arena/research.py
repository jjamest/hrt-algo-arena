"""Reproducible development CV; holdout evaluation is a separate command."""

import argparse
import itertools
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import model
from research_model import FEATURES, ResearchModel, estimate_effects
import sessions

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "research"
FEATURE_SETS = {
    "original3": ("score", "resid_level", "resid_mom3"),
    "price7": ("score", "resid_level", "resid_mom3", "resid_mom1", "resid_mom10", "close_vs_mid", "last_gap"),
    "price11": ("score", "resid_level", "resid_mom3", "resid_mom1", "resid_mom5", "resid_mom10", "resid_mom20", "resid_vs_mean10", "resid_vs_mean25", "close_vs_mid", "last_gap"),
    "asymmetric": ("positive_score", "negative_score", "resid_level", "resid_mom3", "close_vs_mid", "last_gap"),
    "nonlinear": ("score", "resid_level", "resid_mom3", "close_vs_mid", "score_signed_square", "level_cubic"),
}


def sharpe(p, r):
    pnl = np.asarray(p) * np.asarray(r)
    return float(np.sqrt(252) * pnl.mean() / pnl.std(ddof=1))


def candidates():
    configs = []
    for effects, fs, alpha, sizing, K in itertools.product(
        ("template", "pooled", "classes", "deconvolved"), FEATURE_SETS,
        (10.0, 100.0), ("blend", "gk", "rs"), (0.1, 0.0),
    ):
        configs.append(dict(effects=effects, offset=0.5, feature_set=fs, alpha=alpha, sizing=sizing, K=K))
    return configs


def construct(config):
    config = dict(config)
    fs = config.pop("feature_set")
    return ResearchModel(features=FEATURE_SETS[fs], **config)


def run_cv(seed=42, configs=None, tag=""):
    REPORTS.mkdir(parents=True, exist_ok=True)
    cache = REPORTS / "cache"
    cache.mkdir(exist_ok=True)
    df = sessions.get_ins_data().iloc[:8000]
    configs = candidates() if configs is None else configs
    pred = np.zeros((len(df), len(configs)))
    base = np.zeros(len(df))
    fold_id = np.zeros(len(df), dtype=int)
    records = []
    start = time.time()
    suffix = f"seed{seed}" + (f"_{tag}" if tag else "")
    # Save the complete search space before running fits or accessing holdout.
    (REPORTS / f"search_space_{suffix}.json").write_text(json.dumps(configs, indent=2) + "\n")
    for fold, (tr, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=seed).split(df)):
        train, valid = df.iloc[tr], df.iloc[va]
        baseline = model.FinalModel().fit(train.index)
        base[va] = valid.apply(baseline.predict, axis=1)
        fold_id[va] = fold
        for kind in sorted({c["effects"] for c in configs}):
            path = cache / f"seed{seed}_fold{fold}_{kind}_v1.joblib"
            if path.exists():
                arrays = joblib.load(path)
            else:
                m = ResearchModel(effects=kind)
                m.eff = estimate_effects(train.index.to_numpy(), kind)
                arrays = (m.extract(train), m.extract(valid))
                joblib.dump(arrays, path)
            a, b = arrays
            Xtr, vc_tr, vh_blend_tr = a
            Xva, vc_va, vh_blend_va = b
            # Reconstruct GK from the equal-weight blend; RS is extracted separately.
            gk_tr, gk_va = 2 * vh_blend_tr - vc_tr, 2 * vh_blend_va - vc_va
            def rs_values(frame):
                o,h,l,c = (np.log(np.stack(frame[k])) for k in ("open", "high", "low", "close"))
                return np.sqrt(np.maximum(np.mean((h-o)*(h-c)+(l-o)*(l-c), axis=1), 1e-16))
            rs_tr, rs_va = rs_values(train), rs_values(valid)
            vol = {"blend": (vh_blend_tr, vh_blend_va), "gk": (gk_tr, gk_va), "rs": (rs_tr, rs_va)}
            for j, config in enumerate(configs):
                if config["effects"] != kind:
                    continue
                vh_tr, vh_va = vol[config["sizing"]]
                m = construct(config).fit_arrays(Xtr, vc_tr, vh_tr, train.returns.to_numpy())
                pred[va, j] = m.predict_arrays(Xva, vc_va, vh_va)
        print(f"seed {seed} fold {fold+1}/5 complete ({time.time()-start:.1f}s); baseline {sharpe(base[va],valid.returns):.3f}", flush=True)
    y = df.returns.to_numpy()
    for j, config in enumerate(configs):
        folds = [sharpe(pred[fold_id == f,j], y[fold_id == f]) for f in range(5)]
        records.append({"candidate": j, **config, "oof_sharpe": sharpe(pred[:,j],y), "fold_mean": np.mean(folds), "fold_min": min(folds), **{f"fold_{f}":v for f,v in enumerate(folds)}})
    table = pd.DataFrame(records).sort_values("oof_sharpe", ascending=False)
    table.to_csv(REPORTS / f"cv_{suffix}.csv", index=False)
    pd.DataFrame({"session": df.index, "returns": y, "fold": fold_id, "baseline": base}).to_csv(REPORTS / f"baseline_oof_{suffix}.csv", index=False)
    np.savez_compressed(REPORTS / f"oof_{suffix}.npz", predictions=pred, sessions=df.index.to_numpy(), returns=y, fold=fold_id)
    print(f"Baseline pooled OOF Sharpe: {sharpe(base,y):.4f}")
    print(table.head(15).to_string(index=False), flush=True)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    run_cv(args.seed, json.loads(args.configs.read_text()) if args.configs else None, args.tag)
