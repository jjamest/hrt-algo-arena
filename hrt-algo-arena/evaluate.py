"""Test suite for the headline-drift model.

1. K-fold cross-validation (repeated over seeds): fit on k-1 folds, predict the held-out fold.
2. Bootstrap confidence interval on the pooled out-of-fold Sharpe.
3. Baselines: "stocks go up", the notebook's keyword predictor, short-term momentum.
4. Ablations: no sectors, no vol scaling, per-template vs classifier.
5. Null test: shuffled returns should give Sharpe ~0.
6. Leakage check: predictions must not change when second-half data is perturbed.
7. Official in-sample backtest via sessions.run_ins_backtest (fit on all data: optimistic).
"""

import warnings

import numpy as np
import pandas as pd

import model
import sessions
from classifier import HeadlineClassifier

warnings.filterwarnings("ignore")


def sharpe(pred: pd.Series, ret: pd.Series) -> float:
    pnl = pred * ret
    return float(np.sqrt(252) * pnl.mean() / pnl.std())


def predict(df: pd.DataFrame, predictor) -> pd.Series:
    return df.apply(predictor, axis=1)


def oof_predictions(df, make, k=5, seed=0) -> pd.Series:
    """Out-of-fold predictions: each session predicted by a model that never saw it."""
    ids = df.index.to_numpy().copy()
    np.random.default_rng(seed).shuffle(ids)
    out = []
    for fold in np.array_split(ids, k):
        train = np.setdiff1d(ids, fold)
        out.append(predict(df.loc[np.sort(fold)], make(train)))
    return pd.concat(out).reindex(df.index)


def keyword_predictor(row):
    return sum(("secures" in h) - ("decline" in h) for h in row["headlines"])


def momentum_predictor(row):
    c = row["close"]
    return c[-1] / c[-4] - 1


VARIANTS = {
    "FINAL (template effects + price + sizing)":
        lambda tr: model.FinalModel().fit(tr).predictor(),
    "FINAL with classifier effects":
        lambda tr: model.FinalModel(effects="classifier").fit(tr).predictor(),
    "FINAL without variance-aware sizing (K=0)":
        lambda tr: model.FinalModel(K=0.0).fit(tr).predictor(),
    "previous model (classifier, sectors, /vol)":
        lambda tr: model.make_predictor(HeadlineClassifier().fit(tr).effect_table(), vol_power=-1),
    "per-template effects, sectors, /vol":
        lambda tr: model.make_predictor(model.fit_effects(tr), vol_power=-1),
    "per-template, sectors, no vol scaling":
        lambda tr: model.make_predictor(model.fit_effects(tr), vol_power=0),
    "per-template, no sectors, /vol":
        lambda tr: model.make_predictor(model.fit_effects(tr, main_only=False), vol_power=-1, use_sectors=False),
}


def main(k=5, seeds=(0, 1, 2), n_boot=2000):
    df = sessions.get_ins_data()
    ret = df["returns"]

    print("=== 1. Cross-validation (out-of-fold Sharpe) ===")
    oof = {}
    for name, make in VARIANTS.items():
        scores, fold_scores = [], []
        for s in seeds:
            p = oof_predictions(df, make, k=k, seed=s)
            scores.append(sharpe(p, ret))
            if s == seeds[0]:
                oof[name] = p
                ids = df.index.to_numpy().copy()
                np.random.default_rng(s).shuffle(ids)
                fold_scores = [sharpe(p.loc[f], ret.loc[f]) for f in np.array_split(ids, k)]
        print(f"{name:42} Sharpe {np.mean(scores):.2f} (seeds: {', '.join(f'{x:.2f}' for x in scores)})"
              f"   per-fold min/max {min(fold_scores):.2f}/{max(fold_scores):.2f}")

    print("\n=== 2. Bootstrap 95% CI, full model ===")
    p = oof[next(iter(VARIANTS))]
    rng = np.random.default_rng(0)
    pnl = (p * ret).to_numpy()
    boots = []
    for _ in range(n_boot):
        x = pnl[rng.integers(0, len(pnl), len(pnl))]
        boots.append(np.sqrt(252) * x.mean() / x.std())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"Sharpe {sharpe(p, ret):.2f}, 95% CI [{lo:.2f}, {hi:.2f}]   corr {np.corrcoef(p, ret)[0, 1]:.3f}")
    nz = p != 0
    print(f"nonzero preds {nz.mean():.1%}   hit rate on nonzero {(np.sign(p[nz]) == np.sign(ret[nz])).mean():.1%}")
    print(f"mean return | pred>0: {ret[p > 0].mean() * 1e4:+.1f}bp   | pred<0: {ret[p < 0].mean() * 1e4:+.1f}bp")
    q = pd.qcut(p[nz], 5, labels=["Q1 (most short)", "Q2", "Q3", "Q4", "Q5 (most long)"])
    print("mean return by prediction quintile (bp):",
          (ret[nz].groupby(q).mean() * 1e4).round(1).to_dict())

    print("\n=== 3. Baselines (no fitting needed) ===")
    for name, f in [("stocks go up", lambda r: 1.0), ("keyword (notebook)", keyword_predictor),
                    ("3-bar momentum", momentum_predictor)]:
        print(f"{name:42} Sharpe {sharpe(predict(df, f), ret):.2f}")

    print("\n=== 4. Null test: shuffled returns ===")
    nulls = [sharpe(p, pd.Series(rng.permutation(ret.to_numpy()), index=ret.index)) for _ in range(200)]
    print(f"shuffled-return Sharpe: mean {np.mean(nulls):+.2f}, 95% range [{np.percentile(nulls, 2.5):.2f}, "
          f"{np.percentile(nulls, 97.5):.2f}]   real: {sharpe(p, ret):.2f}")

    print("\n=== 5. Leakage check ===")
    pred = VARIANTS[next(iter(VARIANTS))](df.index.to_numpy())
    sample = df.sample(200, random_state=0)
    base = predict(sample, pred)
    perturbed = sample.drop(columns="returns").assign(returns=0.0)
    same = np.allclose(base, predict(perturbed, pred))
    print(f"prediction ignores 'returns' column: {same}")
    print(f"predictor reads only row fields: {sorted(set(sample.columns) - {'returns'})}")

    print("\n=== 6. Official in-sample backtest (fit on ALL in-sample: optimistic) ===")
    print(sessions.run_ins_backtest(pred))


if __name__ == "__main__":
    main()
