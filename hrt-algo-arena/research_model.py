"""Development-only experiments extending the original headline-drift model.

Predictions are positions, rather than calibrated fractional-return forecasts.
All fitted news effects and regressions must be re-estimated inside each fold.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import model
import sessions


def event_group(headline):
    text = model.template(headline)
    if text.startswith("launches next-generation"):
        return "launches next-generation platform"
    if text.startswith("withdraws from"):
        return "withdraws from market"
    return " ".join(text.split()[:3])


@lru_cache(maxsize=1)
def training_arrays():
    bars = sessions.get_ins_full_bars()
    wide = bars.pivot(index="session", columns="bar_ix", values="close")
    return wide.index, np.log(wide.to_numpy()), sessions.get_ins_full_headlines()


def estimate_effects(ids, kind="pooled", offset=0.5):
    if kind in ("template", "pooled", "classes"):
        effects = model.fit_effects(ids, shrink=50.0 if kind == "template" else 0.0)
        if kind == "template":
            return effects.to_dict()
        if kind == "classes":
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(effects.to_numpy()[:, None])
            return dict(zip(effects.index, km.cluster_centers_[km.labels_, 0]))
        # Pool wording variants; weight by training-event frequency.
        _, _, h = training_arrays()
        h = h[h.session.isin(ids)].copy()
        counts = h.headline.map(model.template).value_counts().reindex(effects.index).fillna(1)
        table = pd.DataFrame({"effect": effects, "count": counts})
        table["group"] = [event_group(t) for t in table.index]
        table["weighted"] = table.effect * table["count"]
        pooled = table.groupby("group")[["weighted", "count"]].sum()
        mean = pooled.weighted / (pooled["count"] + 50.0)
        return {t: float(mean[event_group(t)]) for t in effects.index}

    if kind != "deconvolved":
        raise ValueError(kind)
    index, lp_all, headlines = training_arrays()
    ix = index.get_indexer(ids)
    lp = lp_all[ix]
    vc = np.diff(lp[:, :50], axis=1).std(axis=1)
    h = headlines[headlines.session.isin(ids)].copy()
    first = h[h.bar_ix <= 49].groupby("session").headline.agg(list)
    rel = first.map(model.relevance)
    w = np.array([rel.get(s, {}).get(model.sector(t), 0.0) for s, t in zip(h.session, h.headline)])
    h = h[w > 0].copy()
    w = w[w > 0]
    groups = h.headline.map(event_group)
    names = sorted(groups.unique())
    gi = pd.Index(names).get_indexer(groups)
    si = pd.Index(ids).get_indexer(h.session)
    rows, cols, vals = [], [], []
    for lag in range(11):
        bar = h.bar_ix.to_numpy() + lag
        valid = (bar >= 1) & (bar <= 99)
        weight = np.clip((lag + offset) / 10, 0, 1) - np.clip((lag - 1 + offset) / 10, 0, 1)
        rows.append(si[valid] * 99 + bar[valid] - 1)
        cols.append(gi[valid])
        vals.append(w[valid] * weight)
    design = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ids) * 99, len(names))).tocsr()
    target = (np.diff(lp, axis=1) / vc[:, None]).ravel()
    coef = np.linalg.solve((design.T @ design).toarray() + np.eye(len(names)), design.T @ target)
    effect_by_group = dict(zip(names, coef))
    return {t: float(effect_by_group.get(event_group(t), 0.0)) for t in h.headline.map(model.template).unique()}


FEATURES = (
    "score", "resid_level", "resid_mom3", "intercept",
    "resid_mom1", "resid_mom5", "resid_mom10", "resid_mom20",
    "resid_vs_mean10", "resid_vs_mean25", "last_candle", "last_gap",
    "close_vs_mid", "close_vs_mid3", "positive_score", "negative_score",
    "old_news", "off_score", "news_count", "vol_ratio",
    "score_signed_square", "level_cubic",
)


class ResearchModel:
    def __init__(self, effects="pooled", offset=0.5, features=("score", "resid_level", "resid_mom3"), alpha=10.0, sizing="blend", K=0.1, fit_mode="wls", signal_scale="close"):
        self.effects_kind = effects
        self.offset = offset
        self.feature_names = tuple(features)
        self.alpha = alpha
        self.sizing = sizing
        self.K = K
        self.fit_mode = fit_mode
        self.signal_scale = signal_scale

    def extract(self, frame):
        out, vcs, vhs = [], [], []
        for _, row in frame.iterrows():
            price = {}
            for field in ("open", "high", "low", "close"):
                p = np.asarray(row[field], dtype=float)[:50]
                if p.shape != (50,) or not np.isfinite(p).all() or np.any(p <= 0):
                    raise ValueError("Expected 50 finite positive pre-decision OHLC prices")
                price[field] = np.log(p)
            close = price["close"]
            vc = max(float(np.diff(close).std()), 1e-8)
            gk = np.sqrt(max(float(np.mean(0.5 * (price["high"] - price["low"]) ** 2 - (2 * np.log(2) - 1) * (close - price["open"]) ** 2)), 1e-16))
            rs = np.sqrt(max(float(np.mean((price["high"] - price["open"]) * (price["high"] - close) + (price["low"] - price["open"]) * (price["low"] - close))), 1e-16))
            vh = {"blend": (vc + gk) / 2, "close": vc, "gk": gk, "rs": rs, "blend_rs": (vc + rs) / 2}[self.sizing]
            headlines, bars = row["headlines"], row["headline_bars"]
            if len(headlines) != len(bars):
                raise ValueError("Headline and bar counts differ")
            visible = [(h, int(b)) for h, b in zip(headlines, bars) if 0 <= b <= 49]
            rel = model.relevance([h for h, _ in visible])
            expected = np.zeros(50)
            score = pos = neg = off = old = 0.0
            for headline, bar in visible:
                effect = self.eff.get(model.template(headline), 0.0)
                w = rel.get(model.sector(headline), 0.0)
                remaining = float(np.clip((bar + 10 - 49 - self.offset) / 10, 0, 1))
                # offset is the elapsed fraction of the first event bar.
                expected += effect * w * np.clip((np.arange(50) - bar + self.offset) / 10, 0, 1)
                e = effect * w * remaining
                score += e
                pos += max(e, 0)
                neg += min(e, 0)
                off += effect * (1 - w) * remaining
                old += effect * w * (1 - remaining)
            resid = close / vc - expected
            level = resid[-1] - resid[0]
            mid = (price["high"] + price["low"]) / 2
            out.append([score, level, resid[-1] - resid[-4], 1.0,
                        resid[-1] - resid[-2], resid[-1] - resid[-6], resid[-1] - resid[-11], resid[-1] - resid[-21],
                        resid[-1] - resid[-10:].mean(), resid[-1] - resid[-25:].mean(),
                        (close[-1] - price["open"][-1]) / vc, (price["open"][-1] - close[-2]) / vc,
                        (close[-1] - mid[-1]) / vc, np.mean(close[-3:] - mid[-3:]) / vc,
                        pos, neg, old, off, len(visible), np.diff(close[-11:]).std() / vc,
                        score * abs(score), level ** 3 / 100])
            vcs.append(vc)
            vhs.append(vh)
        return np.asarray(out), np.asarray(vcs), np.asarray(vhs)

    def fit(self, frame, effects=None):
        self.eff = estimate_effects(frame.index.to_numpy(), self.effects_kind, self.offset) if effects is None else effects
        X, vc, vh = self.extract(frame)
        self.fit_arrays(X, vc, vh, frame.returns.to_numpy())
        return self

    def fit_arrays(self, X, vc, vh, returns):
        self.columns = [FEATURES.index(n) for n in self.feature_names]
        Z = self.design(X, vc, vh) * (vc / vh)[:, None]
        self.reg = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=self.alpha, fit_intercept=False))
        if self.fit_mode == "wls":
            self.reg.fit(Z, returns / vh)
        elif self.fit_mode == "second_moment":
            # Least squares of 1 on return * position basis directly estimates
            # E[r*F] / E[r^2*F*F']; the conditional second moment includes mean^2.
            self.reg.fit(Z * (returns / vh)[:, None], np.ones(len(returns)))
        else:
            raise ValueError(self.fit_mode)
        return self

    def design(self, X, vc, vh):
        Z = X[:, self.columns].copy()
        if self.signal_scale == "sizing":
            for j, name in enumerate(self.feature_names):
                if name in ("score", "positive_score", "negative_score"):
                    Z[:, j] *= vh / vc
        elif self.signal_scale != "close":
            raise ValueError(self.signal_scale)
        return Z

    def predict_arrays(self, X, vc, vh):
        z = self.reg.predict(self.design(X, vc, vh))
        # The regression was fit to X * vc/vh, so its coefficients map X
        # to expected target return / vc.
        return z * vc / (vh ** 2 * (1 + self.K * z ** 2))

    def predict(self, frame):
        return self.predict_arrays(*self.extract(frame))

    def predict_row(self, row):
        return float(self.predict(pd.DataFrame([row]))[0])
