"""Load local challenge data without importing either existing model.py module."""

from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_DATA = WORKSPACE / "data"


def load_sessions(data_dir=DEFAULT_DATA, *, oos=False):
    data_dir = Path(data_dir)
    prefix = "oos" if oos else "ins"
    bars = pd.read_parquet(data_dir / f"{prefix}_bars.parquet")
    news = pd.read_parquet(data_dir / f"{prefix}_headlines.parquet")
    bars = bars.loc[bars.bar_ix.between(0, 49)]
    news = news.loc[news.bar_ix.between(0, 49)].sort_values(["session", "bar_ix"], kind="stable")
    ids = pd.Index(np.sort(bars.session.unique()), name="session")
    frame = pd.DataFrame(index=ids)
    for field in ("open", "high", "low", "close"):
        wide = bars.pivot(index="session", columns="bar_ix", values=field).reindex(index=ids, columns=range(50))
        frame[field] = list(wide.to_numpy())
    for field, source in (("headlines", "headline"), ("headline_bars", "bar_ix")):
        grouped = news.groupby("session")[source].agg(list).reindex(ids)
        frame[field] = [value if isinstance(value, list) else [] for value in grouped]
    if not oos:
        labels = pd.read_parquet(data_dir / "ins_returns.parquet").set_index("session")
        if not labels.index.is_unique:
            raise ValueError("Target sessions must be unique.")
        frame = frame.join(labels[["returns"]])
        if not np.isfinite(frame.returns).all():
            raise ValueError("Every in-sample session must have a finite target return.")
    return frame


def load_split(frame, split_dir=DEFAULT_DATA / "backtest"):
    split_dir = Path(split_dir)
    development = pd.read_parquet(split_dir / "development.parquet", columns=[]).index
    holdout = pd.read_parquet(split_dir / "holdout.parquet", columns=[]).index
    folds = pd.read_csv(split_dir / "cv_folds.csv").set_index("session")["fold"]
    if (not development.is_unique or not holdout.is_unique or not folds.index.is_unique
            or len(development.intersection(holdout)) or not development.union(holdout).equals(frame.index)
            or set(folds.index) != set(development) or set(folds) != set(range(5))):
        raise ValueError("Expected disjoint, exhaustive development/holdout IDs and five development folds.")
    return frame.loc[development], frame.loc[holdout], folds.reindex(development)
