import json

import joblib
import numpy as np
import pandas as pd
import pytest

from model import MODEL_NAMES, load_model
from sentiment_model import SentimentMagnitudeFeatures, SentimentNewsFeatures, canonical_event_type, headline_sentiment, predecision_volatility, remaining_drift_weight
from train_model import ROOT


@pytest.mark.parametrize("bar,expected", [(0, 0), (39, 0), (40, 0.05), (44, 0.45), (49, 0.95), (50, 0)])
def test_remaining_drift_cutoff(bar, expected):
    assert remaining_drift_weight(bar) == expected


def test_sentiment_ignores_headline_magnitudes_company_and_future():
    close = [1.0] * 50
    frame = pd.DataFrame({"headlines": [["Company sees 3% drop in new customer orders this quarter"], ["Other Company sees 25% drop in new customer orders this quarter", "Company secures $800M contract"]], "headline_bars": [[49], [49, 50]], "returns": [100, -100], "close": [close, close + [np.nan] * 50]})
    features = SentimentNewsFeatures().transform(frame)
    np.testing.assert_array_equal(features[0], features[1])
    np.testing.assert_array_equal(features[0], [0, 0.95, 0, 0])


@pytest.mark.parametrize("transformer_type,news_features", [(SentimentNewsFeatures, 3), (SentimentMagnitudeFeatures, 12)])
def test_volatility_uses_predecision_returns_and_is_price_scale_invariant(transformer_type, news_features):
    returns = np.tile([0.01, -0.02], 25)[:49]
    close = np.r_[1.0, np.cumprod(1.0 + returns)]
    frame = pd.DataFrame({"headlines": [[], [], []], "headline_bars": [[], [], []], "close": [np.ones(50), close, np.r_[close * 10, np.full(50, np.nan)]], "returns": [100, -100, 1000]})
    transformer = transformer_type()
    features = transformer.transform(frame)
    assert features.shape == (3, len(transformer.get_feature_names_out())) == (3, news_features + 1)
    assert transformer.get_feature_names_out()[-1] == "realized_volatility__bars_0_49"
    np.testing.assert_array_equal(features[:, :news_features], np.zeros((3, news_features)))
    np.testing.assert_allclose(features[:, -1], [0, np.std(returns, ddof=1), np.std(returns, ddof=1)], atol=1e-15)


@pytest.mark.parametrize("close", [[], np.ones(49), np.r_[np.ones(49), np.nan], np.r_[np.ones(49), np.inf], np.r_[np.ones(49), 0], np.r_[np.ones(49), -1]])
def test_volatility_rejects_missing_or_invalid_predecision_prices(close):
    with pytest.raises(ValueError, match="50 finite positive close prices"):
        predecision_volatility(close)


@pytest.mark.parametrize("transformer_type", [SentimentNewsFeatures, SentimentMagnitudeFeatures])
def test_features_require_predecision_prices(transformer_type):
    with pytest.raises(ValueError, match="require a 'close' column"):
        transformer_type().transform(pd.DataFrame({"headlines": [[]], "headline_bars": [[]]}))


def test_magnitude_channels_preserve_signs_and_units():
    frame = pd.DataFrame({"headlines": [["Company reports loss of 40", "Company adds 40", "Company reports loss of 12%", "Company reports loss of $40M"]], "headline_bars": [[49] * 4], "close": [np.ones(50)]})
    features = SentimentMagnitudeFeatures().transform(frame)[0]
    named = dict(zip(SentimentMagnitudeFeatures().get_feature_names_out(), features))
    assert named["remaining_drift__bad__amount"] == -38
    assert named["remaining_drift__good__amount"] == 38
    assert named["remaining_drift__bad__percent_points"] == pytest.approx(-11.4)
    assert named["remaining_drift__bad__usd_millions"] == -38


def test_synthetic_neutral_events():
    assert headline_sentiment("Company enters joint venture with a global retailer") == "neutral"
    assert headline_sentiment("Company opens new office in Europe") == "neutral"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_model_callback_and_batch_agree(name):
    path = ROOT / "artifacts" / f"{name}.joblib"
    if not path.exists():
        pytest.skip("Train the models to run saved artifact integration checks.")
    frame = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet").head(5)
    model = joblib.load(path)
    expected_features = 4 if name.startswith("sentiment_") else 13
    assert model.pipeline.named_steps["regression"].n_features_in_ == expected_features
    if name.endswith("_ridge"):
        assert model.pipeline.named_steps["regression"].named_steps["ridge"].alpha == 0.0001
    np.testing.assert_allclose(model.predict(frame), [model.predict_row(row) for _, row in frame.iterrows()], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_holdout_checkpoints_reproduce_saved_predictions(name):
    path = ROOT / "artifacts" / "validation" / f"{name}.joblib"
    if not path.exists():
        pytest.skip("Train the models to run saved artifact integration checks.")
    frame = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet")
    saved = pd.read_csv(ROOT / "reports" / f"{name}_holdout_predictions.csv", index_col="session")
    model = load_model(name, validation=True)
    if name.endswith("_ridge"):
        assert model.pipeline.named_steps["regression"].named_steps["ridge"].alpha == 0.0001
    np.testing.assert_allclose(model.predict(frame.drop(columns="returns")), saved.loc[frame.index, "pred"], rtol=1e-12, atol=1e-12)


def test_saved_split_and_submissions_are_complete():
    if not (ROOT / "reports" / "comparison.csv").exists():
        pytest.skip("Train the models to run saved artifact integration checks.")
    development = pd.read_parquet(ROOT / "data" / "backtest" / "development.parquet")
    holdout = pd.read_parquet(ROOT / "data" / "backtest" / "holdout.parquet")
    assert len(development) == 8000 and len(holdout) == 2000
    assert set(development.index).isdisjoint(holdout.index)
    folds = pd.read_csv(ROOT / "data" / "backtest" / "cv_folds.csv")
    assert folds.session.is_unique and set(folds.session) == set(development.index)
    assert folds.groupby("fold").size().tolist() == [1600] * 5
    for frame in (development, holdout):
        assert max(max(bars, default=-1) for bars in frame.headline_bars) <= 49
        assert all(len(close) == 50 for close in frame.close)
    for name in MODEL_NAMES:
        submission = pd.read_csv(ROOT / f"predictions_{name}.csv")
        assert submission.columns.tolist() == ["headline_id", "pred"]
        assert submission.headline_id.tolist() == list(range(11000, 21000))
        assert np.isfinite(submission.pred).all()
        raw = pd.read_csv(ROOT / f"predictions_{name}_returns.csv")
        np.testing.assert_allclose(submission.pred, raw.pred * 10_000, rtol=1e-10, atol=1e-10)


def test_event_taxonomy_has_50_types():
    path = ROOT / "data" / "backtest" / "development.parquet"
    if not path.exists():
        pytest.skip("Training data not downloaded.")
    frame = pd.read_parquet(path)
    events = {}
    for headlines in frame.headlines:
        for headline in headlines:
            events[canonical_event_type(headline)] = headline_sentiment(headline)
    assert len(events) == 50
    assert pd.Series(events).value_counts().to_dict() == {"neutral": 20, "bad": 15, "good": 15}


@pytest.mark.parametrize("variant,ridge", [("sentiment_svr", "sentiment_ridge"), ("magnitude_svr", "magnitude_ridge"), ("sentiment_linear", "sentiment_ridge")])
def test_variants_use_identical_saved_ridge_features(variant, ridge):
    directory = ROOT / "data" / "backtest"
    for split in ("development", "holdout"):
        path = directory / f"{split}_{variant}_features.parquet"
        if not path.exists():
            pytest.skip("Train the comparison models to verify their feature exports.")
        pd.testing.assert_frame_equal(pd.read_parquet(path), pd.read_parquet(directory / f"{split}_{ridge}_features.parquet"))


@pytest.mark.parametrize("name", ["sentiment_svr", "magnitude_svr"])
def test_svr_scalers_use_development_data_only_and_output_returns(name):
    path = ROOT / "artifacts" / "validation" / f"{name}.joblib"
    if not path.exists():
        pytest.skip("Train the SVR models to verify their fitted scalers.")
    development = pd.read_parquet(ROOT / "data" / "backtest" / "development.parquet")
    features = pd.read_parquet(ROOT / "data" / "backtest" / f"development_{name}_features.parquet").drop(columns="returns")
    model = joblib.load(path)
    regression = model.pipeline.named_steps["regression"]
    target = regression.named_steps["transformedtargetregressor"]
    np.testing.assert_allclose(target.transformer_.mean_[0], development.returns.mean())
    np.testing.assert_allclose(target.transformer_.scale_[0], development.returns.std(ddof=0))
    np.testing.assert_allclose(regression.named_steps["standardscaler"].mean_, features.mean().to_numpy(), atol=1e-12)
    pred = model.predict(development.head(100))
    assert 1e-6 < np.std(pred) < development.returns.std()
