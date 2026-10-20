"""Synthetic news -> ten event categories and signed values -> ridge return.

No company identities, company relationships, prices, or future news are features.
Percentages are percentage points (12% is 12); dollar values are USD millions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


CATEGORIES = (
    "financial_performance",
    "demand_outlook",
    "contracts_partnerships",
    "capital_allocation",
    "products_innovation",
    "operations",
    "legal_regulatory",
    "management",
    "strategy_transactions",
    "routine_other",
)
CHANNELS = ("count", "positive_count", "negative_count", "amount", "percent_points", "usd_millions")
TIME_BASES = ("all", "half_life_5", "half_life_15", "latest_10")
DECISION_BAR = 49

# Explicit template rules: there are no manually labelled event classes to train on.
# Each rule is (pattern, category, direction). Zero means neutral/ambiguous news.
_RULE_SPECS = (
    (r"reports record quarterly revenue|beats analyst expectations|margin improvement", "financial_performance", 1),
    (r"misses quarterly revenue|decline in operating income|rising costs pressuring margins", "financial_performance", -1),
    (r"increase in customer acquisition|reports strong demand|raises full-year guidance", "demand_outlook", 1),
    (r"drop in new customer orders|reports unexpected decline|lowers full-year guidance", "demand_outlook", -1),
    (r"secures .+? contract|signs multi-year partnership|enters joint venture", "contracts_partnerships", 1),
    (r"loses key contract", "contracts_partnerships", -1),
    (r"share buyback program", "capital_allocation", 1),
    (r"significant capital expenditure plan", "capital_allocation", 0),
    (r"announces breakthrough|launches next-generation", "products_innovation", 1),
    (r"delays product launch|recalls products", "products_innovation", -1),
    (r"expands operations|opens new office", "operations", 1),
    (r"warns of supply chain disruptions|withdraws from .+? market", "operations", -1),
    (r"completes planned facility upgrade|begins scheduled maintenance", "operations", 0),
    (r"faces regulatory review|faces class action", "legal_regulatory", -1),
    (r"achieves key regulatory milestone", "legal_regulatory", 1),
    (r"files for regulatory approval", "legal_regulatory", 0),
    (r"steps down unexpectedly", "management", -1),
    (r"names new head|addresses investor concerns", "management", 0),
    (r"completes strategic acquisition", "strategy_transactions", 1),
    (r"restructuring plan, cites challenging market conditions", "strategy_transactions", -1),
    (r"explores strategic alternatives|in talks for potential merger|major organizational restructuring|revises long-term strategy|board meeting to discuss", "strategy_transactions", 0),
    (r"wins industry award", "routine_other", 1),
    (r"confirms participation|to present at|to host investor day|files routine patent|sees mixed results|publishes annual sustainability report|schedules annual shareholder meeting", "routine_other", 0),
)
RULES = tuple((re.compile(pattern, re.I), category, direction) for pattern, category, direction in _RULE_SPECS)
_NEGATIVE = r"\b(?:loss(?:es)?|lost|lose[sd]?|declin\w*|drop\w*|decreas\w*|fall\w*|fell|down|reduc\w*|cut\w*|miss\w*|lower\w*)\b"
_POSITIVE = r"\b(?:add\w*|gain\w*|increas\w*|ris\w*|rose|up|grow\w*|grew|improv\w*|rais\w*|secures|buyback)\b"
_POLARITY = re.compile(f"(?P<negative>{_NEGATIVE})|(?P<positive>{_POSITIVE})", re.I)
_NUMBER = re.compile(
    r"(?<![\w.])(?P<prefix>[+-]?)\s*(?P<currency>US\$|USD\s*|\$)?\s*"
    r"(?P<sign>[+-]?)(?P<value>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>billion|million|thousand|[bmk](?![a-z]))?"
    r"\s*(?P<percent>%|percent(?:age points?)?\b)?",
    re.I,
)
_CLAUSE_BOUNDARY = re.compile(r";|,(?!\d)|\b(?:and|but|while)\b", re.I)


@dataclass(frozen=True)
class NewsEvent:
    category: str
    direction: int
    amount: float = 0.0
    percent_points: float = 0.0
    usd_millions: float = 0.0
    matched_template: bool = False


def _nearby_direction(text: str, match: re.Match, default: int) -> int:
    """Scope signs to their numeric clause, preserving explicit + and - signs."""
    explicit = match["sign"] or match["prefix"]
    if explicit:
        return -1 if explicit == "-" else 1
    left, right = 0, len(text)
    for boundary in _CLAUSE_BOUNDARY.finditer(text):
        if boundary.end() <= match.start():
            left = boundary.end()
        elif boundary.start() >= match.end():
            right = boundary.start()
            break
    candidates = []
    for cue in _POLARITY.finditer(text, left, right):
        distance = min(abs(cue.end() - match.start()), abs(cue.start() - match.end()))
        candidates.append((distance, -1 if cue.lastgroup == "negative" else 1))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else (default or 1)


@lru_cache(maxsize=100_000)
def classify_headline(headline: str) -> NewsEvent:
    """One category plus signed numeric channels, with unknown-template auditing."""
    if not isinstance(headline, str):
        raise TypeError("Headlines must be strings.")
    text = headline.replace("−", "-").lower()
    category, direction, matched = "routine_other", 0, False
    for pattern, candidate, candidate_direction in RULES:
        if pattern.search(text):
            category, direction, matched = candidate, candidate_direction, True
            break
    if not matched:
        cue = _POLARITY.search(text)
        if cue:
            direction = -1 if cue.lastgroup == "negative" else 1

    values = {"amount": 0.0, "percent_points": 0.0, "usd_millions": 0.0}
    for number in _NUMBER.finditer(text):
        value = float(number["value"].replace(",", ""))
        value *= _nearby_direction(text, number, direction)
        scale = (number["scale"] or "").lower()
        multiplier = {"b": 1e9, "billion": 1e9, "m": 1e6, "million": 1e6, "k": 1e3, "thousand": 1e3}.get(scale, 1.0)
        if number["percent"]:
            values["percent_points"] += value
        elif number["currency"]:
            values["usd_millions"] += value * multiplier / 1e6
        else:
            values["amount"] += value * multiplier
    return NewsEvent(category, direction, **values, matched_template=matched)


def feature_names() -> list[str]:
    return [f"{category}__{basis}__{channel}" for category in CATEGORIES for basis in TIME_BASES for channel in CHANNELS]


def session_features(row: Mapping) -> np.ndarray:
    """Use only news at bars 0..49, with fixed (unlearned) temporal bases."""
    headlines, bars = row["headlines"], row["headline_bars"]
    if len(headlines) != len(bars):
        raise ValueError("Each headline must have exactly one headline bar.")
    features = np.zeros((len(CATEGORIES), len(TIME_BASES), len(CHANNELS)), dtype=np.float64)
    for headline, bar in zip(headlines, bars, strict=True):
        if not np.isfinite(bar) or int(bar) != bar or bar < 0:
            raise ValueError("Headline bars must be nonnegative finite integers.")
        if bar > DECISION_BAR:
            continue
        event = classify_headline(headline)
        age = DECISION_BAR - bar
        weights = np.array([1.0, 2.0 ** (-age / 5.0), 2.0 ** (-age / 15.0), float(age < 10)])
        channels = np.array([1.0, float(event.direction > 0), float(event.direction < 0), event.amount, event.percent_points, event.usd_millions])
        features[CATEGORIES.index(event.category)] += weights[:, None] * channels[None, :]
    return features.ravel()


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(index=frame.index, columns=feature_names(), dtype=float)
    values = np.stack([session_features(row) for row in frame.to_dict("records")])
    return pd.DataFrame(values, index=frame.index, columns=feature_names())


@dataclass
class NewsReturnModel:
    regression: Pipeline

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.regression.predict(build_features(frame))

    def predict_row(self, row: Mapping) -> float:
        features = pd.DataFrame([session_features(row)], columns=feature_names())
        return float(self.regression.predict(features)[0])


def performance(returns, predictions) -> dict[str, float | int]:
    returns, predictions = np.asarray(returns, dtype=float), np.asarray(predictions, dtype=float)
    if returns.shape != predictions.shape or returns.ndim != 1 or len(returns) < 2:
        raise ValueError("Returns and predictions need matching one-dimensional shapes and at least two sessions.")
    if not np.isfinite(returns).all() or not np.isfinite(predictions).all():
        raise ValueError("Returns and predictions must be finite.")
    pnl = returns * predictions
    correlation = np.corrcoef(returns, predictions)[0, 1] if np.std(predictions) > 0 and np.std(returns) > 0 else 0.0
    return {
        "sessions": len(returns),
        "sharpe": float(np.sqrt(252) * pnl.mean() / (pnl.std(ddof=1) + 1e-12)),
        "correlation": float(correlation),
        "mse": float(np.mean((returns - predictions) ** 2)),
        "total_pnl": float(pnl.sum()),
        "mean_absolute_position": float(np.abs(predictions).mean()),
    }


def sharpe_scorer(estimator, features, returns) -> float:
    return performance(returns, estimator.predict(features))["sharpe"]
