"""Joint event-response estimation, return forecasting, and risk-aware sizing."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, FEATURE_SETS, extract_observations, observe, response_path


@dataclass(frozen=True)
class ModelConfig:
    feature_set: str = "core"
    alpha: float = 10.0
    risk_penalty: float = 0.1
    effect_shrinkage: float = 5.0

    def __post_init__(self):
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        if not all(np.isfinite(x) and x >= 0 for x in (self.alpha, self.risk_penalty, self.effect_shrinkage)):
            raise ValueError("Regularization and risk penalties must be finite and nonnegative.")


class SectorDriftModel:
    """Predictions are relative positions; expected_returns gives fractional returns.

    The first stage uses only training sessions' observed bars, without target
    returns or second-half paths. The second stage learns the supplied target.
    """

    def __init__(self, config=None):
        self.config = config or ModelConfig()

    def fit_effects(self, frame):
        if frame.empty or not frame.index.is_unique:
            raise ValueError("Training sessions must be nonempty and unique.")
        observations = [observe(row) for _, row in frame.iterrows()]
        families = sorted({family for obs in observations for _, family, weight in obs.events if weight})
        lookup = {family: i for i, family in enumerate(families)}
        rr, cc, vv = [], [], []
        times = np.arange(50)
        for i, obs in enumerate(observations):
            for bar, family, weight in obs.events:
                if not weight:
                    continue
                response = np.diff(response_path(times, bar)) * weight
                active = np.flatnonzero(response)
                rr.extend(i * 49 + active)
                cc.extend([lookup[family]] * len(active))
                vv.extend(response[active])
        n = len(frame) * 49
        # An unpenalized bar intercept separates common drift from event effects.
        design = sparse.coo_matrix((vv, (rr, cc)), shape=(n, len(families))).tocsr()
        design = sparse.hstack([design, np.ones((n, 1))], format="csr")
        target = np.concatenate([np.diff(obs.log_prices[3]) / obs.close_vol for obs in observations])
        penalty = np.full(len(families) + 1, self.config.effect_shrinkage)
        penalty[-1] = 0.0
        gram = (design.T @ design).toarray() + np.diag(penalty)
        coefficients = np.linalg.lstsq(gram, design.T @ target, rcond=None)[0]
        self.effects_ = dict(zip(families, coefficients[:-1]))
        self.bar_intercept_ = float(coefficients[-1])
        self.effect_fit_sessions_ = frame.index.to_numpy().copy()
        return self

    def features(self, frame):
        if not hasattr(self, "effects_"):
            raise RuntimeError("Fit headline effects before extracting features.")
        observations = [observe(row) for _, row in frame.iterrows()]
        return pd.DataFrame(extract_observations(observations, self.effects_), index=frame.index,
                            columns=[*FEATURE_NAMES, "close_vol", "risk_vol"])

    def fit_regression(self, features, returns):
        if not features.index.is_unique or not len(features):
            raise ValueError("Training sessions must be nonempty and unique.")
        if isinstance(returns, pd.Series) and not returns.index.equals(features.index):
            raise ValueError("Training targets must have the same session order as features.")
        y = np.asarray(returns, dtype=float)
        if y.shape != (len(features),) or not np.isfinite(y).all():
            raise ValueError("Training returns must be finite and match the feature rows.")
        vc, vh = features.close_vol.to_numpy(), features.risk_vol.to_numpy()
        columns = list(FEATURE_SETS[self.config.feature_set])
        # No centering: coefficients map features to E[return] / close_vol.
        # An explicit column supplies an intercept in these normalized units.
        x = np.column_stack([features[columns].to_numpy(), np.ones(len(features))])
        self.regression_ = make_pipeline(StandardScaler(with_mean=False),
                                         Ridge(alpha=self.config.alpha, fit_intercept=False))
        self.regression_.fit(x * (vc / vh)[:, None], y / vh)
        self.fit_sessions_ = features.index.to_numpy().copy()
        return self

    def fit(self, frame):
        self.fit_effects(frame.drop(columns="returns"))
        return self.fit_regression(self.features(frame), frame.returns)

    def predict_features(self, features, *, expected_returns=False):
        if not hasattr(self, "regression_"):
            raise RuntimeError("Fit the return regression before predicting.")
        if features.empty:
            return np.empty(0)
        columns = list(FEATURE_SETS[self.config.feature_set])
        x = np.column_stack([features[columns].to_numpy(), np.ones(len(features))])
        z = self.regression_.predict(x)
        mu = z * features.close_vol.to_numpy()
        if expected_returns:
            return mu
        variance = features.risk_vol.to_numpy() ** 2 * (1 + self.config.risk_penalty * z ** 2)
        return mu / variance

    def predict(self, frame):
        return self.predict_features(self.features(frame))

    def expected_returns(self, frame):
        return self.predict_features(self.features(frame), expected_returns=True)

    def predict_row(self, row):
        return float(self.predict(pd.DataFrame([row]))[0])

    def save(self, path):
        joblib.dump(self, path)

    def details(self):
        scaler, regression = self.regression_.steps[0][1], self.regression_.steps[1][1]
        return {"config": asdict(self.config), "training_sessions": len(self.fit_sessions_),
                "effects": {key: float(value) for key, value in self.effects_.items()},
                "bar_intercept": self.bar_intercept_,
                "coefficients": dict(zip([*FEATURE_SETS[self.config.feature_set], "intercept"],
                                         (regression.coef_ / scaler.scale_).tolist()))}


@lru_cache(maxsize=2)
def load_model(*, validation=True):
    name = "validation.joblib" if validation else "final.joblib"
    return joblib.load(Path(__file__).resolve().parent / "artifacts" / name)


def my_prediction(row):
    """Use the development-only checkpoint, including for official backtests."""
    return load_model().predict_row(row)
