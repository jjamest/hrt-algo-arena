"""Check the supplied 10-bar drift hypothesis using development inputs only.

Estimate each event type's per-bar impact using overlapping news drift kernels
and observed bar 1..49 returns. Never use holdout sessions, hidden future bars, or
the target 49->59 return to estimate these research coefficients.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from company_features import visible_news
from sentiment_model import canonical_event_type, headline_sentiment
from train_model import ROOT, load_sessions


def research(output_dir: Path = ROOT):
    ins = load_sessions(ROOT / "data", "ins", include_closes=True)
    development = ins.iloc[:int(0.8 * len(ins))]
    counts, examples = Counter(), {}
    for headlines in development.headlines:
        for headline in headlines:
            event = canonical_event_type(headline)
            counts[event] += 1
            examples[event] = headline
    events = sorted(counts)
    lookup = {event: i for i, event in enumerate(events)}
    xtx, xty = np.zeros((len(events) + 1, len(events) + 1)), np.zeros(len(events) + 1)
    total_y2, observations = 0.0, 0
    kernel = np.array([0.5] + [1.0] * 9 + [0.5])
    for row in development.to_dict("records"):
        design = np.zeros((50, len(events) + 1))
        design[:, -1] = 1
        for headline, bar in visible_news(row):
            length = min(11, 50 - bar)
            design[bar:bar + length, lookup[canonical_event_type(headline)]] += kernel[:length]
        close = np.asarray(row["close"])
        response = 1e4 * (close[1:] / close[:-1] - 1)
        design = design[1:]
        xtx += design.T @ design
        xty += design.T @ response
        total_y2 += response @ response
        observations += len(response)
    inverse = np.linalg.inv(xtx + 1e-6 * np.eye(len(xty)))
    coefficients = inverse @ xty
    residual_variance = (total_y2 - 2 * coefficients @ xty + coefficients @ xtx @ coefficients) / (observations - len(xty))
    standard_errors = np.sqrt(np.diag(inverse) * residual_variance)
    table = pd.DataFrame({
        "event_type": events,
        "development_headlines": [counts[event] for event in events],
        "sentiment": [headline_sentiment(examples[event]) for event in events],
        "per_bar_effect_bp": coefficients[:-1],
        "standard_error_bp": standard_errors[:-1],
        "example": [examples[event] for event in events],
    })
    table["empirical_direction_at_half_bp"] = np.where(table.per_bar_effect_bp > 0.5, "good", np.where(table.per_bar_effect_bp < -0.5, "bad", "neutral"))
    path = Path(output_dir) / "reports" / "event_response_research.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(table[["event_type", "sentiment", "per_bar_effect_bp", "empirical_direction_at_half_bp"]].to_string(index=False))
    print('Taxonomy:', table.sentiment.value_counts().to_dict())
    return table


if __name__ == "__main__":
    research()
