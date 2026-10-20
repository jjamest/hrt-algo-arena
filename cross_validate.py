"""Reproduce out-of-fold predictions using the saved development fold assignments."""

import argparse
import json

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, cross_val_predict

from model import MODEL_NAMES
from news_model import performance
from train_model import ROOT
from train_models import specifications


def cross_validate(name="sentiment_ridge"):
    data = pd.read_parquet(ROOT / "data" / "backtest" / "development.parquet")
    folds = pd.read_csv(ROOT / "data" / "backtest" / "cv_folds.csv").set_index("session").loc[data.index, "fold"]
    metrics = json.loads((ROOT / "reports" / f"{name}_metrics.json").read_text())
    transformer, estimator, _ = specifications()[name]
    estimator.set_params(**metrics["selected_params"])
    pred = cross_val_predict(clone(estimator), transformer.transform(data.drop(columns="returns")), data.returns, cv=PredefinedSplit(folds.to_numpy()), n_jobs=1)
    result = performance(data.returns, pred)
    print(json.dumps(result, indent=2))
    print("Selected-parameter OOF estimate; parameters were selected using these folds. Independent evaluation is in backtest.py.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="sentiment_ridge")
    cross_validate(parser.parse_args().model)
