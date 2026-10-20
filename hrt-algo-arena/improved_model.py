"""Jointly estimate pooled headline drifts and size positions using observed risk.

Only training sessions contribute to fitted headline effects. Training may use
their complete 100-bar paths; prediction always stops at the close of bar 49.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import model
import sessions


def event_family(headline: str) -> str:
    text = model.template(headline)
    if text.startswith("launches next-generation"):
        return "launches next-generation platform"
    if text.startswith("withdraws from"):
        return "withdraws from market"
    return " ".join(text.split()[:3])


def observed_row(row) -> dict:
    """Validate and isolate the inputs actually available at the trade time."""
    result = {}
    for name in ("open", "high", "low", "close"):
        values = np.asarray(row[name], dtype=float)[:50]
        if values.shape != (50,) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{name} requires 50 finite positive observed prices.")
        result[name] = values
    if len(row["headlines"]) != len(row["headline_bars"]):
        raise ValueError("Each headline must have exactly one bar.")
    news = []
    for headline, bar in zip(row["headlines"], row["headline_bars"], strict=True):
        if not np.isfinite(bar) or bar < 0 or bar != int(bar):
            raise ValueError("Headline bars must be nonnegative finite integers.")
        if bar <= 49:
            news.append((int(bar), headline))
    news.sort(key=lambda item: item[0])
    result["headline_bars"] = [bar for bar, _ in news]
    result["headlines"] = [headline for _, headline in news]
    return result


class JointDriftModel:
    """Pooled, overlapping news-response regression plus residual price features."""

    def __init__(self, shrink=5.0, offset=0.5, intercept=True, K=0.1,
                 vol_blend=0.5, vol_power=2.0, pooled=True, joint=True,
                 momentum_lags=(3,), raw_intercept=False):
        self.shrink = shrink
        self.offset = offset
        self.intercept = intercept
        self.K = K
        self.vol_blend = vol_blend
        self.vol_power = vol_power
        self.pooled = pooled
        self.joint = joint
        self.momentum_lags = tuple(momentum_lags)
        self.raw_intercept = raw_intercept
        if shrink < 0 or not 0 <= offset <= 1 or K < 0 or not 0 <= vol_blend <= 1:
            raise ValueError("Invalid drift regularization, timing, or risk parameter.")
        if any(lag < 1 or lag > 49 or int(lag) != lag for lag in self.momentum_lags):
            raise ValueError("Momentum lags must be integers from 1 through 49.")

    def _key(self, headline):
        return event_family(headline) if self.pooled else model.template(headline)

    def _effects(self, ids, df):
        news = sessions.get_ins_full_headlines()
        news = news.loc[news.session.isin(ids)]
        if not self.joint:
            raw = model.fit_effects(ids, shrink=0.0)
            if not self.pooled:
                return raw.to_dict()
            # Pool the original marginal estimates by training-headline count.
            counts = news.headline.map(model.template).value_counts()
            table = pd.DataFrame({"effect": raw, "count": counts.reindex(raw.index)})
            table["family"] = [self._key(t) for t in table.index]
            table["weighted"] = table.effect * table["count"]
            grouped = table.groupby("family")[["weighted", "count"]].sum()
            return (grouped.weighted / (grouped["count"] + self.shrink * 10)).to_dict()
        bars = sessions.get_ins_full_bars()
        bars = bars.loc[bars.session.isin(ids)]
        prices = bars.pivot(index="session", columns="bar_ix", values="close").loc[ids]
        log_prices = np.log(prices.to_numpy())
        vol = np.maximum(np.diff(log_prices[:, :50], axis=1).std(axis=1), 1e-8)
        keys = sorted({self._key(h) for h in news.headline})
        lookup = {key: i for i, key in enumerate(keys)}
        size = len(keys) + 1
        xtx, xty = np.zeros((size, size)), np.zeros(size)
        grouped = news.groupby("session")
        t = np.arange(log_prices.shape[1])
        for i, session_id in enumerate(ids):
            row = df.loc[session_id]
            rel = model.relevance(row.headlines)
            design = np.zeros((len(t), size))
            if session_id in grouped.groups:
                for h in grouped.get_group(session_id).itertuples():
                    weight = rel.get(model.sector(h.headline), 0.0)
                    if weight:
                        path = np.clip((t - h.bar_ix + self.offset) / model.RAMP, 0, 1)
                        design[:, lookup[self._key(h.headline)]] += weight * path
            design = np.diff(design, axis=0)
            design[:, -1] = 1.0
            response = np.diff(log_prices[i]) / vol[i]
            xtx += design.T @ design
            xty += design.T @ response
        penalty = np.full(size, self.shrink)
        penalty[-1] = 0
        coefficients = np.linalg.solve(xtx + np.diag(penalty), xty)
        self.bar_intercept_ = float(coefficients[-1])
        return dict(zip(keys, coefficients[:-1]))

    def features(self, row):
        row = observed_row(row)
        close = np.log(row["close"])
        vc = max(float(np.diff(close).std()), 1e-8)
        rel = model.relevance(row["headlines"])
        t = np.arange(50)
        expected = np.zeros(50)
        score = 0.0
        for bar, headline in zip(row["headline_bars"], row["headlines"], strict=True):
            effect = rel.get(model.sector(headline), 0.0) * self.eff.get(self._key(headline), 0.0)
            expected += effect * vc * np.clip((t - bar + self.offset) / model.RAMP, 0, 1)
            at_trade = np.clip((49 - bar + self.offset) / model.RAMP, 0, 1)
            at_exit = np.clip((59 - bar + self.offset) / model.RAMP, 0, 1)
            score += effect * (at_exit - at_trade)
        residual = close - expected
        x = [score, (residual[-1] - residual[0]) / vc]
        x.extend((residual[-1] - residual[-lag - 1]) / vc for lag in self.momentum_lags)
        if self.intercept:
            x.append(1.0)
        if self.raw_intercept:
            x.append(0.0025 / vc)
        vg = model.garman_klass(row)
        vh = max((1 - self.vol_blend) * vc + self.vol_blend * vg, 1e-8)
        return np.asarray(x), vc, vh

    def fit(self, session_ids=None):
        df = sessions.get_ins_data()
        ids = df.index.to_numpy() if session_ids is None else np.sort(np.asarray(session_ids))
        if not len(ids) or len(np.unique(ids)) != len(ids) or not np.isin(ids, df.index).all():
            raise ValueError("Training IDs must be unique, nonempty, labelled sessions.")
        df = df.loc[ids]
        self.fit_sessions_ = ids.copy()
        self.eff = self._effects(ids, df)
        feats = [self.features(row) for _, row in df.iterrows()]
        x = np.stack([f[0] for f in feats])
        vc = np.asarray([f[1] for f in feats])
        vh = np.asarray([f[2] for f in feats])
        w = vc / vh
        self.coef = np.linalg.lstsq(x * w[:, None], df.returns.to_numpy() / vh, rcond=None)[0]
        return self

    def predict(self, row):
        if not hasattr(self, "coef"):
            raise ValueError("Fit the model before prediction.")
        x, vc, vh = self.features(row)
        z = float(x @ self.coef)
        return z * vc / (vh ** self.vol_power * (1 + self.K * z ** 2))

    def predict_frame(self, frame):
        return pd.Series([self.predict(row) for _, row in frame.iterrows()], index=frame.index, name="pred")

    def predictor(self):
        return self.predict
