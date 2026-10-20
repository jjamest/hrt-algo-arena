"""Prediction-boundary and regression tests independent of training data files."""

import numpy as np
import pandas as pd
import pytest

from research_model import FEATURES, ResearchModel, event_group


def sample_row():
    close = np.exp(np.cumsum(np.random.default_rng(12).normal(0, 0.002, 50)))
    return pd.Series({
        "close": close, "open": close * 0.9998,
        "high": close * 1.001, "low": close * 0.999,
        "headlines": [
            "Alpha Software reports strong demand in Europe",
            "Beta Networks secures $500M contract with a logistics provider",
            "Gamma Energy warns of supply chain disruptions",
        ],
        "headline_bars": [8, 49, 48], "returns": 999.0,
    })


def fitted_stub():
    from model import template
    row = sample_row()
    m = ResearchModel()
    m.eff = {template(h): v for h, v in zip(row.headlines, [1.3, 1.4, -1.4])}
    X, vc, vh = m.extract(pd.DataFrame([row]))
    train = np.repeat(X, 30, axis=0) + np.random.default_rng(0).normal(0, .1, (30, len(FEATURES)))
    m.fit_arrays(train, np.repeat(vc,30), np.repeat(vh,30), np.linspace(-.01,.01,30))
    return m, row


def test_prediction_ignores_future_prices_news_and_target():
    m, row = fitted_stub()
    base = m.predict_row(row)
    altered = row.copy()
    for col in ("open", "high", "low", "close"):
        altered[col] = np.r_[row[col], np.repeat(10000.0,50)]
    altered["headlines"] = row.headlines + ["Other Retail reports strong demand in Asia"] * 20
    altered["headline_bars"] = row.headline_bars + list(range(50,70))
    altered["returns"] = -999.0
    assert m.predict_row(altered) == base
    assert m.predict_row(row.drop("returns")) == base


def test_last_headline_has_half_bar_elapsed():
    m, row = fitted_stub()
    X, _, _ = m.extract(pd.DataFrame([row]))
    assert X[0, FEATURES.index("score")] == pytest.approx(1.4 * .95)


def test_company_and_number_changes_pool_same_event():
    assert event_group("Alpha Software secures $500M contract with a logistics provider") == event_group("Beta Energy secures $120M contract with a research institute")


@pytest.mark.parametrize("bad", [np.zeros(50), np.ones(49), np.full(50,np.nan)])
def test_invalid_prices_raise(bad):
    m, row = fitted_stub()
    row["close"] = bad
    with pytest.raises(ValueError, match="pre-decision"):
        m.predict_row(row)


@pytest.mark.parametrize("kind", ["template", "pooled", "classes", "deconvolved"])
def test_effect_fit_is_invariant_to_heldout_prices_and_news(monkeypatch, kind):
    import sessions
    from research_model import estimate_effects, training_arrays
    rng = np.random.default_rng(0)
    ids = np.arange(1000,1008)
    price = np.exp(np.cumsum(rng.normal(0,.002,(8,100)),axis=1))
    bars = pd.DataFrame({"session":np.repeat(ids,100),"bar_ix":np.tile(np.arange(100),8),"close":price.ravel()})
    headlines = pd.DataFrame([
        {"session":s,"bar_ix":b,"headline":h}
        for s in ids for b,h in [
            (5,"Alpha Software reports strong demand in Europe"),
            (25,"Beta Networks secures $500M contract with a logistics provider"),
            (45,"Alpha Software warns of supply chain disruptions"),
            (65,"Beta Networks opens new office in Europe"),
        ]
    ])
    monkeypatch.setattr(sessions,"get_ins_full_bars",lambda:bars.copy())
    monkeypatch.setattr(sessions,"get_ins_full_headlines",lambda:headlines.copy())
    training_arrays.cache_clear()
    a = estimate_effects(ids[:6],kind)
    bars.loc[bars.session.isin(ids[6:]),"close"] *= np.exp(np.tile(np.linspace(-3,3,100),2))
    headlines.loc[headlines.session.isin(ids[6:]),"headline"] = "Other Energy announces breakthrough in secret technology"
    training_arrays.cache_clear()
    b = estimate_effects(ids[:6],kind)
    assert a == b
    training_arrays.cache_clear()
