"""Risk-sized sentiment and normalized position models for pattern research."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentiment_model import SentimentNewsFeatures, volatility_column


class RiskSizedSentimentModel:
    """Baseline expected returns, optionally divided by observed variance."""

    def __init__(self, risk_sizing=False):
        self.risk_sizing = risk_sizing

    def fit(self, frame):
        self.features_ = SentimentNewsFeatures()
        self.regression_ = make_pipeline(StandardScaler(), Ridge(alpha=0.0001))
        self.regression_.fit(self.features_.transform(frame), frame.returns)
        self.fit_sessions_ = frame.index.to_numpy().copy()
        return self

    def expected_returns(self, frame):
        return self.regression_.predict(self.features_.transform(frame))

    def predict(self, frame):
        mu = self.expected_returns(frame)
        if self.risk_sizing:
            return mu / np.maximum(volatility_column(frame), 1e-8) ** 2
        return mu


@dataclass
class NormalizedPositionModel:
    """One fixed training-derived scale, with separate return and position APIs."""

    estimator: object
    scale: float

    def __post_init__(self):
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Position scale must be finite and positive.")

    def predict(self, frame):
        return self.estimator.predict(frame) / self.scale

    def expected_returns(self, frame):
        return self.estimator.expected_returns(frame)

    def predict_row(self, row):
        import pandas as pd

        return float(self.predict(pd.DataFrame([row]))[0])
