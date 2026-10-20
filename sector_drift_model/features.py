"""Fixed market assumptions adapted from hrt-algo-arena/model.py.

Only bars 0..49 are observable. A headline starts halfway through its bar and
completes its response ten bars later. Numeric headline magnitudes are ignored.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

DECISION_BAR, EXIT_BAR, RAMP, OFFSET = 49, 59, 10, 0.5
VOL_FLOOR = 1e-8
SECTORS = {
    "finance": "Advisors Asset Capital Financial Holdings Investments Partners Securities",
    "health": "Biopharma Biosciences Biotech Diagnostics Genomics Pharmaceuticals Sciences Therapeutics",
    "tech": "Computing Devices Labs Microchips Networks Software Systems Technologies",
    "energy": "Energy Fuels Grid Industries Power Renewables Resources Solutions",
    "consumer": "Brands Commerce Goods Marketplace Outlets Retail Stores Trading",
}
SUFFIX_SECTOR = {word: sector for sector, words in SECTORS.items() for word in words.split()}
COMPANY_PREFIX = re.compile(r"^(?:[A-Z][\w&.'-]*\s)+")
NUMBERS = re.compile(r"\$[\d,.]+[MBK]?|\d+(?:\.\d+)?%?")
FEATURE_NAMES = ("news_score", "residual_level", "residual_momentum_3",
                 "residual_momentum_1", "residual_momentum_10", "close_vs_mid", "last_gap")
FEATURE_SETS = {"core": FEATURE_NAMES[:3], "price": FEATURE_NAMES}


@lru_cache(maxsize=100_000)
def parse_headline(headline):
    if not isinstance(headline, str):
        raise ValueError("Headlines must be strings.")
    words = headline.split()
    company = " ".join(words[:2])
    sector = SUFFIX_SECTOR.get(words[1]) if len(words) > 1 else None
    text = NUMBERS.sub("N", COMPANY_PREFIX.sub("", headline))
    if text.startswith("launches next-generation"):
        family = "launches next-generation platform"
    elif text.startswith("withdraws from"):
        family = "withdraws from market"
    else:
        family = " ".join(text.split()[:3])
    return company, sector, family


def response_path(times, headline_bar):
    return np.clip((np.asarray(times) - headline_bar + OFFSET) / RAMP, 0.0, 1.0)


@dataclass
class Observation:
    log_prices: np.ndarray
    events: list
    close_vol: float
    risk_vol: float


def observe(row):
    """Discard future data before parsing companies, sectors, or prices."""
    prices = []
    for field in ("open", "high", "low", "close"):
        values = np.asarray(row[field][:50], dtype=float)
        if values.shape != (50,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{field} requires 50 finite positive observed prices.")
        prices.append(np.log(values))
    if len(row["headlines"]) != len(row["headline_bars"]):
        raise ValueError("Each headline must have exactly one bar.")
    visible = []
    for headline, bar in zip(row["headlines"], row["headline_bars"], strict=True):
        if not np.isfinite(bar) or bar < 0 or int(bar) != bar:
            raise ValueError("Headline bars must be nonnegative finite integers.")
        if bar <= DECISION_BAR:
            visible.append((int(bar), *parse_headline(headline)))
    companies = {company: sector for _, company, sector, _ in visible}
    counts = Counter(sector for sector in companies.values() if sector is not None)
    main = {sector for sector, count in counts.items() if count == max(counts.values())} if counts else set()
    events = [(bar, family, 1.0 / len(main) if sector in main else 0.0)
              for bar, _, sector, family in visible]
    o, h, low, c = prices
    vc = max(float(np.diff(c).std(ddof=0)), VOL_FLOOR)
    gk_var = np.mean(0.5 * (h - low) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2)
    vg = np.sqrt(max(float(gk_var), 0.0))
    return Observation(np.asarray(prices), events, vc, max((vc + vg) / 2, VOL_FLOOR))


def extract_observations(observations, effects):
    rows = []
    times = np.arange(50)
    for obs in observations:
        o, h, low, c = obs.log_prices
        expected = np.zeros(50)
        score = 0.0
        for bar, family, relevance in obs.events:
            effect = relevance * effects.get(family, 0.0)
            expected += effect * response_path(times, bar)
            score += effect * (response_path(EXIT_BAR, bar) - response_path(DECISION_BAR, bar))
        residual = (c - c[0]) / obs.close_vol - expected
        rows.append([score, residual[-1] - residual[0], residual[-1] - residual[-4],
                     residual[-1] - residual[-2], residual[-1] - residual[-11],
                     (c[-1] - (h[-1] + low[-1]) / 2) / obs.close_vol,
                     (o[-1] - c[-2]) / obs.close_vol, obs.close_vol, obs.risk_vol])
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURE_NAMES) + 2)
