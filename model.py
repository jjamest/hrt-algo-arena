"""Challenge-compatible prediction entry point; defaults to sentiment + volatility ridge."""

from functools import lru_cache
from pathlib import Path

import joblib

MODEL_NAMES = ("sentiment_ridge", "magnitude_ridge", "lightgbm", "sentiment_svr", "magnitude_svr", "sentiment_linear")


@lru_cache(maxsize=12)
def load_model(name="sentiment_ridge", *, validation=False):
    if name not in MODEL_NAMES:
        raise ValueError(f"Choose one of {MODEL_NAMES}.")
    directory = Path(__file__).resolve().parent / "artifacts"
    if validation:
        directory /= "validation"
    return joblib.load(directory / f"{name}.joblib")


def my_prediction(row):
    return load_model().predict_row(row)
