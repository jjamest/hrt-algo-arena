"""Learn residual price dynamics from training-session paths, then calibrate at 49."""

from __future__ import annotations

import numpy as np
import pandas as pd

import model
import sessions
from improved_model import JointDriftModel, observed_row


class DynamicsModel(JointDriftModel):
    def __init__(self, dynamics_lags=(1, 3, 10), first_window=49, horizon=10,
                 price_mode="replace", **kwargs):
        super().__init__(raw_intercept=True, **kwargs)
        self.dynamics_lags = tuple(dynamics_lags)
        self.first_window = first_window
        self.horizon = horizon
        self.price_mode = price_mode

    def _fit_dynamics(self, ids):
        bars = sessions.get_ins_full_bars()
        prices = bars.loc[bars.session.isin(ids)].pivot(
            index="session", columns="bar_ix", values="close").loc[ids]
        lp = np.log(prices.to_numpy())
        vc = np.maximum(np.diff(lp[:, :50], axis=1).std(axis=1), 1e-8)
        news = sessions.get_ins_full_headlines()
        news = news.loc[news.session.isin(ids)]
        observed = sessions.get_ins_data().loc[ids]
        lookup = {session_id: i for i, session_id in enumerate(ids)}
        rel = {session_id: model.relevance(row.headlines)
               for session_id, row in observed.iterrows()}
        t = np.arange(lp.shape[1])
        expected = np.zeros_like(lp)
        for h in news.itertuples():
            weight = rel[h.session].get(model.sector(h.headline), 0.0)
            effect = self.eff.get(self._key(h.headline), 0.0) * weight
            if effect:
                expected[lookup[h.session]] += effect * np.clip(
                    (t - h.bar_ix + self.offset) / model.RAMP, 0, 1)
        residual = (lp - lp[:, :1]) / vc[:, None] - (expected - expected[:, :1])
        windows = np.arange(self.first_window, lp.shape[1] - self.horizon)
        design = [residual[:, windows]]
        design.extend(residual[:, windows] - residual[:, windows - lag]
                      for lag in self.dynamics_lags)
        design.append(np.ones((len(ids), len(windows))))
        x = np.stack(design, axis=-1).reshape(-1, len(design))
        y = (residual[:, windows + self.horizon] - residual[:, windows]).ravel()
        self.dynamics_coef_ = np.linalg.lstsq(x, y, rcond=None)[0]
        self.dynamics_observations_ = len(y)

    def _price_basis(self, row):
        row = observed_row(row)
        lp = np.log(row["close"])
        vc = max(float(np.diff(lp).std()), 1e-8)
        rel = model.relevance(row["headlines"])
        expected = np.zeros(50)
        for bar, h in zip(row["headline_bars"], row["headlines"], strict=True):
            effect = self.eff.get(self._key(h), 0.0) * rel.get(model.sector(h), 0.0)
            expected += effect * np.clip((np.arange(50) - bar + self.offset) / model.RAMP, 0, 1)
        residual = (lp - lp[0]) / vc - (expected - expected[0])
        x = [residual[-1]]
        x.extend(residual[-1] - residual[-lag - 1] for lag in self.dynamics_lags)
        x.append(1.0)
        return np.asarray(x)

    def features(self, row):
        x, vc, vh = super().features(row)
        if not hasattr(self, "dynamics_coef_"):
            return x, vc, vh
        signal = float(self._price_basis(row) @ self.dynamics_coef_)
        if self.price_mode == "replace":
            x = np.r_[x[0], signal, x[-2:]]
        elif self.price_mode == "augment":
            x = np.r_[x, signal]
        else:
            raise ValueError(self.price_mode)
        return x, vc, vh

    def fit(self, session_ids=None):
        data = sessions.get_ins_data()
        ids = data.index.to_numpy() if session_ids is None else np.sort(np.asarray(session_ids))
        if not len(ids) or len(np.unique(ids)) != len(ids) or not np.isin(ids, data.index).all():
            raise ValueError("Training IDs must be unique, nonempty, labelled sessions.")
        self.fit_sessions_ = ids.copy()
        self.eff = self._effects(ids, data.loc[ids])
        self._fit_dynamics(ids)
        feats = [self.features(row) for _, row in data.loc[ids].iterrows()]
        x = np.stack([f[0] for f in feats])
        vc = np.asarray([f[1] for f in feats])
        vh = np.asarray([f[2] for f in feats])
        w = vc / vh
        self.coef = np.linalg.lstsq(x * w[:, None], data.loc[ids].returns.to_numpy() / vh, rcond=None)[0]
        return self
