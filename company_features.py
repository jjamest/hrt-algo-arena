"""Sector one-hot encoding and training-only news/price response associations.

There are no separate company price series or explicit traded-company IDs in the
challenge. The most-mentioned company is a target proxy. A relationship score is
a shrunk correlation of source-company signed news with that session's same-bar
price return, not a direct correlation of two traded company return series.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from news_model import CATEGORIES, CHANNELS, TIME_BASES, classify_headline, feature_names, session_features

SECTORS = ("technology", "healthcare", "energy", "financial", "consumer", "unknown")
RELATIONSHIPS = ("primary", "positive", "negative", "unrelated", "unknown")
_SUFFIXES = {
    "technology": ("Technologies", "Systems", "Networks", "Software", "Computing", "Microchips", "Devices", "Solutions"),
    "healthcare": ("Biotech", "Biopharma", "Pharmaceuticals", "Therapeutics", "Biosciences", "Genomics", "Sciences", "Diagnostics", "Labs"),
    "energy": ("Energy", "Power", "Grid", "Fuels", "Resources", "Renewables"),
    "financial": ("Holdings", "Partners", "Investments", "Trading Co", "Advisors", "Capital", "Securities", "Financial", "Asset Group"),
    "consumer": ("Stores", "Retail Group", "Commerce", "Marketplace", "Outlets", "Goods", "Brands"),
}
_ACTION = re.compile(
    r"\s+(?=(?:reports|announces|secures|sees|confirms|completes|names|delays|warns|launches|expands|faces|explores|to host|files|wins|opens|misses|revises|recalls|begins|loses|signs|enters|to present|withdraws|in talks|beats|lowers|raises|publishes|schedules|board meeting|achieves|CEO|CFO|CTO|COO|Chief)\b)"
)


@lru_cache(maxsize=100_000)
def company_name(headline: str) -> str:
    match = _ACTION.search(headline)
    return headline[:match.start()].strip() if match else "unknown"


@lru_cache(maxsize=1000)
def company_sector(company: str) -> str:
    for sector, suffixes in _SUFFIXES.items():
        if any(company.lower().endswith(" " + suffix.lower()) for suffix in suffixes):
            return sector
    return "unknown"


def visible_news(row) -> list[tuple[str, int]]:
    # Reuse all baseline input validation and enforce the same news cutoff.
    if len(row["headlines"]) != len(row["headline_bars"]):
        raise ValueError("Each headline must have exactly one headline bar.")
    news = []
    for headline, bar in zip(row["headlines"], row["headline_bars"], strict=True):
        if not np.isfinite(bar) or int(bar) != bar or bar < 0:
            raise ValueError("Headline bars must be nonnegative finite integers.")
        if bar <= 49:
            news.append((headline, int(bar)))
    return sorted(news, key=lambda item: item[1])


def primary_company(news: list[tuple[str, int]]) -> tuple[str, float]:
    companies = [company_name(headline) for headline, _ in news]
    counts = Counter(company for company in companies if company != "unknown")
    if not counts:
        return "unknown", 0.0
    # A tie goes to the earliest mentioned company. It never uses a return label.
    primary, count = counts.most_common(1)[0]
    return primary, count / len(news)


def event_strength(event) -> float:
    if event.direction == 0:
        return 0.0
    magnitude = abs(event.percent_points) / 10 if event.percent_points else abs(event.usd_millions) / 500 if event.usd_millions else 1.0
    return event.direction * float(np.clip(magnitude, 0.25, 4.0))


def _correlation(stats: np.ndarray) -> float:
    n, sx, sy, sxx, syy, sxy = stats
    if n < 3:
        return 0.0
    vx, vy = sxx - sx * sx / n, syy - sy * sy / n
    return float(np.clip((sxy - sx * sy / n) / np.sqrt(vx * vy), -1, 1)) if vx > 1e-12 and vy > 1e-16 else 0.0


class CompanyNewsFeatures(TransformerMixin, BaseEstimator):
    """Learn response relationships inside each CV fold; inference uses only news."""

    def __init__(self, pair_shrinkage: float = 30.0, sector_shrinkage: float = 100.0, relation_threshold: float = 0.08):
        self.pair_shrinkage = pair_shrinkage
        self.sector_shrinkage = sector_shrinkage
        self.relation_threshold = relation_threshold

    def fit(self, X: pd.DataFrame, y=None):
        self.pair_stats_ = defaultdict(lambda: np.zeros(6))
        self.sector_stats_ = defaultdict(lambda: np.zeros(6))
        self.global_stats_ = np.zeros(6)
        self.primary_stats_ = np.zeros(6)
        self.fit_sessions_ = list(X.index)
        self.observations_ = 0
        for row in X.to_dict("records"):
            close = np.asarray(row["close"], dtype=float)[:50]
            if len(close) != 50 or not np.isfinite(close).all() or (close <= 0).any():
                raise ValueError("Relationship fitting requires 50 finite positive pre-decision close prices.")
            news = visible_news(row)
            primary, _ = primary_company(news)
            if primary == "unknown":
                continue
            collisions = Counter(bar for _, bar in news)
            for headline, bar in news:
                source = company_name(headline)
                strength = event_strength(classify_headline(headline))
                # At bar zero there is no previous close. Simultaneous headlines
                # have ambiguous attribution, so omit them from relationship fitting.
                if source == "unknown" or not strength or bar == 0 or collisions[bar] != 1:
                    continue
                response = close[bar] / close[bar - 1] - 1
                stats = np.array([1, strength, response, strength * strength, response * response, strength * response])
                self.pair_stats_[primary, source] += stats
                if source == primary:
                    self.primary_stats_ += stats
                else:
                    self.sector_stats_[company_sector(primary), company_sector(source)] += stats
                    self.global_stats_ += stats
                self.observations_ += 1
        # Plain dictionaries are portable in saved joblib artifacts.
        self.pair_stats_ = dict(self.pair_stats_)
        self.sector_stats_ = dict(self.sector_stats_)
        self.primary_correlation_ = _correlation(self.primary_stats_)
        self.n_features_in_ = len(X.columns)
        return self

    def association(self, primary: str, source: str) -> float:
        check_is_fitted(self, "pair_stats_")
        if primary == "unknown" or source == "unknown":
            return 0.0
        if primary == source:
            return 1.0
        sector_stats = self.sector_stats_.get((company_sector(primary), company_sector(source)), np.zeros(6))
        weight = sector_stats[0] / (sector_stats[0] + self.sector_shrinkage)
        prior = weight * _correlation(sector_stats) + (1 - weight) * _correlation(self.global_stats_)
        stats = self.pair_stats_.get((primary, source), np.zeros(6))
        weight = stats[0] / (stats[0] + self.pair_shrinkage)
        return float(weight * _correlation(stats) + (1 - weight) * prior)

    def relationship(self, primary: str, source: str) -> str:
        if primary == "unknown" or source == "unknown":
            return "unknown"
        if primary == source:
            return "primary"
        score = self.association(primary, source)
        if score >= self.relation_threshold:
            return "positive"
        if score <= -self.relation_threshold:
            return "negative"
        return "unrelated"

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        base = feature_names()
        names = [f"news__{name}" for name in base]
        names += [f"relationship__{relationship}__{name}" for relationship in RELATIONSHIPS for name in base]
        names += [f"association_weighted__{name}" for name in base]
        names += [f"primary_sector__{sector}" for sector in SECTORS]
        names += [f"news_sector_share__{sector}" for sector in SECTORS]
        names += [f"relationship_share__{relationship}" for relationship in RELATIONSHIPS]
        names += ["primary_mention_share"]
        return np.array(names, dtype=object)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "pair_stats_")
        if X.empty:
            return np.empty((0, len(self.get_feature_names_out())))
        return np.stack([self._transform_row(row) for row in X.to_dict("records")])

    def _transform_row(self, row) -> np.ndarray:
        base = session_features(row)
        news = visible_news(row)
        primary, confidence = primary_company(news)
        shape = (len(CATEGORIES), len(TIME_BASES), len(CHANNELS))
        roles = np.zeros((len(RELATIONSHIPS), *shape))
        weighted = np.zeros(shape)
        sector_onehot, sector_counts = np.zeros(len(SECTORS)), np.zeros(len(SECTORS))
        role_counts = np.zeros(len(RELATIONSHIPS))
        sector_onehot[SECTORS.index(company_sector(primary))] = 1
        for headline, bar in news:
            company = company_name(headline)
            role = self.relationship(primary, company)
            role_ix = RELATIONSHIPS.index(role)
            event = classify_headline(headline)
            age = 49 - bar
            weights = np.array([1, 2 ** (-age / 5), 2 ** (-age / 15), float(age < 10)])
            channels = np.array([1, float(event.direction > 0), float(event.direction < 0), event.amount, event.percent_points, event.usd_millions])
            block = weights[:, None] * channels[None, :]
            category = CATEGORIES.index(event.category)
            roles[role_ix, category] += block
            weighted[category] += self.association(primary, company) * block
            sector_counts[SECTORS.index(company_sector(company))] += 1
            role_counts[role_ix] += 1
        denominator = max(len(news), 1)
        return np.concatenate([base, roles.ravel(), weighted.ravel(), sector_onehot, sector_counts / denominator, role_counts / denominator, [confidence]])

    def association_report(self) -> pd.DataFrame:
        check_is_fitted(self, "pair_stats_")
        rows = []
        for (primary, source), stats in sorted(self.pair_stats_.items()):
            rows.append({"primary_proxy": primary, "news_company": source, "primary_sector": company_sector(primary), "source_sector": company_sector(source), "observations": int(stats[0]), "raw_event_response_correlation": _correlation(stats), "shrunk_association": self.association(primary, source), "relationship": self.relationship(primary, source)})
        return pd.DataFrame(rows)


class CompanyReturnModel:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(frame)

    def predict_row(self, row) -> float:
        # No prices or target labels are needed at prediction time.
        frame = pd.DataFrame({"headlines": [row["headlines"]], "headline_bars": [row["headline_bars"]]})
        return float(self.predict(frame)[0])
