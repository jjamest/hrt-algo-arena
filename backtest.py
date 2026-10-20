"""Reproduce a holdout backtest using the development-only model checkpoint."""

import argparse
import json

import pandas as pd

from model import MODEL_NAMES, load_model
from news_model import performance
from train_model import ROOT


def backtest(name="sentiment_ridge"):
    data = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet")
    model = load_model(name, validation=True)
    pred = model.predict(data.drop(columns="returns"))
    result = performance(data.returns, pred)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="sentiment_ridge")
    backtest(parser.parse_args().model)
