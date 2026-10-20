"""Checks for the observation boundary and learned event-response pipeline."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from .features import observe, parse_headline, response_path
from .model import ModelConfig, SectorDriftModel


@pytest.fixture
def sample_frame():
    rng = np.random.default_rng(18)
    rows = []
    for i in range(60):
        positive_bar, negative_bar = 5 + i % 25, 12 + i % 23
        last_positive = i % 2 == 0
        last = "Amber Systems secures $500M contract" if last_positive else "Azure Labs loses key contract"
        lp = np.r_[0.0, np.cumsum(rng.normal(0, 0.0008, 49))]
        lp += 0.004 * response_path(np.arange(50), positive_bar)
        lp -= 0.004 * response_path(np.arange(50), negative_bar)
        lp += (0.004 if last_positive else -0.004) * response_path(np.arange(50), 49)
        close = np.exp(lp)
        opening = close * np.exp(rng.normal(0, 0.0001, 50))
        rows.append({"open": opening, "high": np.maximum(opening, close) * 1.0005,
                     "low": np.minimum(opening, close) / 1.0005, "close": close,
                     "headlines": ["Amber Systems secures $500M contract", "Azure Labs loses key contract",
                                   "Cobalt Energy secures $900M contract", last],
                     "headline_bars": [positive_bar, negative_bar, 48, 49],
                     "returns": (0.003 if last_positive else -0.003) + rng.normal(0, 0.001)})
    return pd.DataFrame(rows, index=pd.Index(range(1000, 1060), name="session"))


@pytest.mark.parametrize("bar,remaining", [(39, 0.0), (40, 0.05), (44, 0.45), (49, 0.95)])
def test_response_remaining_fraction(bar, remaining):
    assert response_path(59, bar) - response_path(49, bar) == pytest.approx(remaining)


def test_family_pools_company_magnitude_and_wording():
    assert parse_headline("Amber Systems secures $500M contract")[-1] == parse_headline("Azure Labs secures $2B contract")[-1]
    assert parse_headline("Amber Systems launches next-generation trading platform")[-1] == parse_headline("Azure Labs launches next-generation diagnostics platform")[-1]


def test_distinct_companies_determine_sector_and_ties(sample_frame):
    row = sample_frame.iloc[0].to_dict()
    row["headlines"] = ["Amber Systems secures $500M contract"] * 5 + ["Azure Labs loses key contract", "Cobalt Energy secures $500M contract"]
    row["headline_bars"] = [49] * 7
    assert [event[2] for event in observe(row).events] == [1.0] * 6 + [0.0]
    row["headlines"] = row["headlines"][:5] + row["headlines"][-1:]
    row["headline_bars"] = [49] * 6
    assert [event[2] for event in observe(row).events] == [0.5] * 6


def test_fit_and_prediction_ignore_second_half_and_effects_ignore_labels(sample_frame):
    future = sample_frame.copy(deep=True)
    for field in ("open", "high", "low", "close"):
        future[field] = [list(values) + ["unobserved"] * 50 for values in future[field]]
    future["headlines"] = [list(h) + ["Delta Energy loses key contract", "Echo Fuels loses key contract"] for h in future.headlines]
    future["headline_bars"] = [list(b) + [50, 99] for b in future.headline_bars]
    model = SectorDriftModel().fit(sample_frame)
    other = SectorDriftModel().fit(future)
    assert model.effects_ == other.effects_
    np.testing.assert_array_equal(model.predict(sample_frame), model.predict(future.assign(returns=1e10)))
    np.testing.assert_array_equal(model.predict(sample_frame), other.predict(future))
    changed_labels = SectorDriftModel().fit_effects(future.assign(returns=-1e10))
    assert changed_labels.effects_ == model.effects_


def test_joint_fit_learns_effect_signs_from_observed_paths(sample_frame):
    model = SectorDriftModel().fit(sample_frame)
    assert model.effects_["secures N contract"] > 0
    assert model.effects_["loses key contract"] < 0
    assert set(model.effect_fit_sessions_) == set(sample_frame.index)
    assert set(model.fit_sessions_) == set(sample_frame.index)


def test_batch_callback_and_saved_checkpoint_agree(sample_frame, tmp_path):
    model = SectorDriftModel(ModelConfig(feature_set="price")).fit(sample_frame)
    model.save(tmp_path / "validation.joblib")
    saved = joblib.load(tmp_path / "validation.joblib")
    np.testing.assert_allclose(saved.predict(sample_frame), [saved.predict_row(row) for _, row in sample_frame.iterrows()], rtol=1e-12)
    assert len(saved.predict(sample_frame.iloc[:0])) == 0


def test_price_scale_invariance_and_unknown_news(sample_frame):
    model = SectorDriftModel().fit(sample_frame)
    scaled = sample_frame.copy()
    for field in ("open", "high", "low", "close"):
        scaled[field] = [values * 100 for values in scaled[field]]
    np.testing.assert_allclose(model.predict(sample_frame), model.predict(scaled), rtol=1e-10, atol=1e-8)
    row = sample_frame.iloc[0].to_dict()
    row["headlines"] = ["Unknown announces an unfamiliar event"]
    row["headline_bars"] = [49]
    assert np.isfinite(model.predict_row(row))


def test_flat_prices_produce_finite_predictions(sample_frame):
    flat = sample_frame.copy()
    for field in ("open", "high", "low", "close"):
        flat[field] = [np.ones(50) for _ in range(len(flat))]
    model = SectorDriftModel().fit(flat)
    assert np.isfinite(model.predict(flat)).all()


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
def test_invalid_observed_prices_fail(sample_frame, field):
    row = sample_frame.iloc[0].to_dict()
    row[field] = np.r_[np.ones(49), np.nan]
    with pytest.raises(ValueError, match="50 finite positive observed prices"):
        observe(row)


@pytest.mark.parametrize("bar", [-1, 1.5, np.inf, np.nan])
def test_invalid_headline_bars_fail(sample_frame, bar):
    row = sample_frame.iloc[0].to_dict()
    row["headline_bars"] = [bar] * len(row["headlines"])
    with pytest.raises(ValueError, match="nonnegative finite integers"):
        observe(row)


def test_misaligned_labels_and_duplicate_sessions_fail(sample_frame):
    stage = SectorDriftModel().fit_effects(sample_frame)
    with pytest.raises(ValueError, match="same session order"):
        stage.fit_regression(stage.features(sample_frame), sample_frame.returns.iloc[::-1])
    with pytest.raises(ValueError, match="nonempty and unique"):
        SectorDriftModel().fit(pd.concat([sample_frame, sample_frame]))


def test_validation_artifact_reproduces_holdout_and_excludes_its_ids():
    from .backtest import ROOT, metrics
    from .data import load_sessions, load_split

    path = ROOT / "artifacts" / "validation.joblib"
    if not path.exists() or not (ROOT / "reports" / "holdout_predictions.csv").exists():
        pytest.skip("Train the new model to check saved-artifact integration.")
    development, holdout, _ = load_split(load_sessions())
    model = joblib.load(path)
    assert set(model.fit_sessions_) == set(development.index)
    assert set(model.effect_fit_sessions_) == set(development.index)
    assert set(model.fit_sessions_).isdisjoint(holdout.index)
    saved = pd.read_csv(ROOT / "reports" / "holdout_predictions.csv", index_col="session")
    pred = model.predict(holdout.drop(columns="returns"))
    np.testing.assert_allclose(pred, saved.loc[holdout.index, "pred"], rtol=1e-12, atol=1e-10)
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert metrics(holdout.returns, pred)["sharpe"] == pytest.approx(report["holdout"]["sharpe"], abs=1e-12)
