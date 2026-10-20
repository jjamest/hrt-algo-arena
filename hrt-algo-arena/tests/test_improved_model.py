import copy

import numpy as np
import pandas as pd
import pytest

import model
import sessions
from improved_model import JointDriftModel, event_family, observed_row


@pytest.fixture(scope="module")
def fitted():
    ids = sessions.get_ins_data().index[:200]
    return JointDriftModel().fit(ids)


def test_template_pooling_preserves_event_and_removes_incidental_detail():
    assert event_family("A Technologies secures $12M contract with a major supplier") == event_family(
        "B Systems secures $2.5B contract with a national agency")
    assert event_family("A Technologies launches next-generation cloud platform") == event_family(
        "B Systems launches next-generation precision devices")
    assert event_family("A Energy withdraws from Europe market") == event_family(
        "B Power withdraws from North America market")
    assert event_family("A Energy reports strong demand for solar") != event_family(
        "A Energy reports unexpected decline in demand")


def test_future_prices_news_and_target_cannot_change_predictions(fitted):
    row = copy.deepcopy(sessions.get_ins_data().iloc[250])
    expected = fitted.predict(row)
    row["returns"] = 1e100
    for field in ("open", "high", "low", "close"):
        row[field] = np.r_[row[field], np.full(50, np.nan)]
    row["headlines"] = list(row["headlines"]) + ["A Technologies secures $100B contract"] * 40
    row["headline_bars"] = list(row["headline_bars"]) + [50] * 40
    assert fitted.predict(row) == expected


def test_price_scale_does_not_change_predictions(fitted):
    row = copy.deepcopy(sessions.get_ins_data().iloc[251])
    expected = fitted.predict(row)
    for field in ("open", "high", "low", "close"):
        row[field] = row[field] * 20
    assert fitted.predict(row) == pytest.approx(expected, rel=1e-10, abs=1e-9)


def test_training_respects_session_boundary(monkeypatch):
    ids = sessions.get_ins_data().index[:100]
    first = JointDriftModel().fit(ids)
    full_bars = sessions.get_ins_full_bars()
    full_news = sessions.get_ins_full_headlines()
    data = sessions.get_ins_data()
    full_bars.loc[~full_bars.session.isin(ids), "close"] *= 500
    full_news.loc[~full_news.session.isin(ids), "headline"] = "poisoned validation headline"
    data.loc[~data.index.isin(ids), "returns"] = 1e100
    monkeypatch.setattr(sessions, "get_ins_full_bars", lambda: full_bars)
    monkeypatch.setattr(sessions, "get_ins_full_headlines", lambda: full_news)
    monkeypatch.setattr(sessions, "get_ins_data", lambda: data)
    second = JointDriftModel().fit(ids)
    assert first.eff == second.eff
    np.testing.assert_array_equal(first.coef, second.coef)
    np.testing.assert_array_equal(second.fit_sessions_, ids)


def test_single_row_and_batch_predictions_agree(fitted):
    frame = sessions.get_ins_data().iloc[250:255]
    np.testing.assert_allclose(fitted.predict_frame(frame), frame.apply(fitted.predict, axis=1))
    assert np.isfinite(fitted.predict_frame(frame)).all()


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
@pytest.mark.parametrize("bad", [np.zeros(50), np.ones(49), np.full(50, np.nan)])
def test_rejects_invalid_observed_prices(field, bad):
    row = copy.deepcopy(sessions.get_ins_data().iloc[0])
    row[field] = bad
    with pytest.raises(ValueError, match="50 finite positive"):
        observed_row(row)


@pytest.mark.parametrize("bar", [-1, 4.5, np.nan])
def test_rejects_invalid_news_times(bar):
    row = copy.deepcopy(sessions.get_ins_data().iloc[0])
    row["headlines"] = ["A Technologies reports strong demand"]
    row["headline_bars"] = [bar]
    with pytest.raises(ValueError, match="finite integers"):
        observed_row(row)


def test_requires_fit_and_valid_training_ids():
    with pytest.raises(ValueError, match="Fit the model"):
        JointDriftModel().predict(sessions.get_ins_data().iloc[0])
    for ids in ([], [1000, 1000], [999999]):
        with pytest.raises(ValueError, match="Training IDs"):
            JointDriftModel().fit(ids)


def test_consistent_half_bar_remaining_drift():
    fitted = JointDriftModel(intercept=False)
    headline = "A Technologies reports strong demand for devices"
    fitted.eff = {event_family(headline): 1.0}
    row = {field: np.exp(np.arange(50) * 0.001 + np.sin(np.arange(50)) * 0.001)
           for field in ("open", "high", "low", "close")}
    row["headlines"] = [headline]
    for bar, expected in ((39, 0), (40, 0.05), (49, 0.95)):
        row["headline_bars"] = [bar]
        assert fitted.features(row)[0][0] == pytest.approx(expected)
