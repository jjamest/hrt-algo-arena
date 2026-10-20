"""Sentiment drift and pre-decision volatility features for return prediction."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from company_features import company_name, visible_news
from news_model import classify_headline

SENTIMENTS = ("good", "bad", "neutral")


def headline_sentiment(headline: str) -> str:
    # An office opening is routine in this synthetic taxonomy. All other signs
    # are the explicit event-template signs, not company identities or numbers.
    routine = any(phrase in headline.lower() for phrase in ("opens new office", "enters joint venture"))
    direction = 0 if routine else classify_headline(headline).direction
    return "good" if direction > 0 else "bad" if direction < 0 else "neutral"


def remaining_drift_weight(bar: int) -> float:
    """10-bar constant drift, half-bar first/last weights; trade after bar 49.

    A bar-40 headline has 0.5 drift bars left; bar 49 has 9.5 left. A bar-39
    headline has none. The target window is closes 49->59, not the current bar.
    """
    return float(np.clip((bar - 39.5) / 10.0, 0, 1)) if 0 <= bar <= 49 else 0.0


def canonical_event_type(headline: str) -> str:
    company = company_name(headline)
    if company == "unknown":
        return "unknown"
    tail = headline[len(company) + 1:]
    tail = re.sub(r"^(CEO|CFO|CTO|COO|Chief .+? Officer) ", "", tail).lower()
    if tail.startswith("launches next-generation"):
        return "launches next-generation platform"
    if tail.startswith("withdraws from"):
        return "withdraws from market"
    tail = re.sub(r"\$?\d+(?:\.\d+)?[mb%]?", "<number>", tail)
    return " ".join(tail.split()[:3])


def predecision_volatility(close) -> float:
    """Sample standard deviation of the 49 simple returns within bars 0--49."""
    prices = np.asarray(close[:50], dtype=float)
    if prices.shape != (50,) or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Volatility requires 50 finite positive close prices from bars 0--49.")
    returns = prices[1:] / prices[:-1] - 1.0
    return float(np.std(returns, ddof=1))


def volatility_column(frame: pd.DataFrame) -> np.ndarray:
    if "close" not in frame.columns:
        raise ValueError("Volatility features require a 'close' column with bars 0--49.")
    return np.fromiter((predecision_volatility(close) for close in frame["close"]), dtype=float, count=len(frame))


class SentimentNewsFeatures(TransformerMixin, BaseEstimator):
    """Three fixed sentiment counts, weighted by drift left, plus volatility."""

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array([*[f"remaining_drift__{name}" for name in SENTIMENTS], "realized_volatility__bars_0_49"], dtype=object)

    def transform(self, X):
        volatility = volatility_column(X)
        features = np.zeros((len(X), 3), dtype=float)
        for i, row in enumerate(X.to_dict("records")):
            for headline, bar in visible_news(row):
                features[i, SENTIMENTS.index(headline_sentiment(headline))] += remaining_drift_weight(bar)
        return np.column_stack((features, volatility))


class SentimentMagnitudeFeatures(SentimentNewsFeatures):
    """Three sentiments with signed magnitude channels, plus observed volatility."""

    def get_feature_names_out(self, input_features=None):
        names = [f"remaining_drift__{sentiment}__{channel}" for sentiment in SENTIMENTS for channel in ("count", "amount", "percent_points", "usd_millions")]
        return np.array([*names, "realized_volatility__bars_0_49"], dtype=object)

    def transform(self, X):
        volatility = volatility_column(X)
        features = np.zeros((len(X), 3, 4), dtype=float)
        for i, row in enumerate(X.to_dict("records")):
            for headline, bar in visible_news(row):
                event = classify_headline(headline)
                weight = remaining_drift_weight(bar)
                channels = np.array([1.0, event.amount, event.percent_points, event.usd_millions])
                features[i, SENTIMENTS.index(headline_sentiment(headline))] += weight * channels
        return np.column_stack((features.reshape(len(X), 12), volatility))


@dataclass
class SentimentReturnModel:
    pipeline: object

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(frame)

    def predict_row(self, row) -> float:
        columns = ("headlines", "headline_bars", "close")
        frame = pd.DataFrame([{name: row[name] for name in columns if name in row}])
        return float(self.predict(frame)[0])
