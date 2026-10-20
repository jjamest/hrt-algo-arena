from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from news_model import CATEGORIES, NewsReturnModel, build_features, classify_headline, feature_names, performance, session_features


@pytest.mark.parametrize("text,channel,expected", [
    ("Company reports a loss of 40", "amount", -40),
    ("Company adds 40", "amount", 40),
    ("Company reports a loss of 12%", "percent_points", -12),
    ("Company sees 25% drop in new customer orders this quarter", "percent_points", -25),
    ("Company sees 7% margin improvement in latest quarter", "percent_points", 7),
    ("Company misses quarterly revenue estimates by 8%", "percent_points", -8),
    ("Company announces $1.2B share buyback program", "usd_millions", 1200),
    ("Company secures $500M contract with a global retailer", "usd_millions", 500),
    ("Company reports a loss of $40M", "usd_millions", -40),
    ("Company reports -12%", "percent_points", -12),
    ("Company adds +40", "amount", 40),
])
def test_signed_numeric_units(text, channel, expected):
    event = classify_headline(text)
    assert getattr(event, channel) == expected
    assert all(getattr(event, other) == 0 for other in ("amount", "percent_points", "usd_millions") if other != channel)


def test_separate_numeric_clauses():
    event = classify_headline("Company reports loss of 40 and adds 12%")
    assert event.amount == -40
    assert event.percent_points == 12


def test_unknown_template_is_auditable():
    assert not classify_headline("Company publishes previously unseen news").matched_template


def test_no_future_price_target_or_company_identity_features():
    row = {"headlines": ["Company secures $500M contract with a global retailer"], "headline_bars": [49]}
    expected = session_features(row)
    changed = {**row, "headlines": ["Different Corp secures $500M contract with a global retailer", "Company loses key contract"], "headline_bars": [49, 50], "returns": 500, "close": [999] * 100, "session": 123}
    np.testing.assert_array_equal(expected, session_features(changed))


def test_recency_weights_and_empty_news():
    text = "Company secures $500M contract with a global retailer"
    late = session_features({"headlines": [text], "headline_bars": [49]})
    early = session_features({"headlines": [text], "headline_bars": [44]})
    names = feature_names()
    prefix = "contracts_partnerships__"
    assert early[names.index(prefix + "half_life_5__count")] == late[names.index(prefix + "half_life_5__count")] / 2
    assert not session_features({"headlines": [], "headline_bars": []}).any()


def test_bad_bars_and_misaligned_news_fail():
    for bars in ([np.nan], [-1], [1.5], []):
        with pytest.raises(ValueError):
            session_features({"headlines": ["news"], "headline_bars": bars})


def test_single_session_and_batch_predictions_agree():
    frame = pd.DataFrame({"headlines": [["Company adds 40"], ["Company reports a loss of 40"], []], "headline_bars": [[49], [40], []]})
    features = build_features(frame)
    estimator = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(features, [0.01, -0.01, 0])
    model = NewsReturnModel(estimator)
    np.testing.assert_allclose(model.predict(frame), [model.predict_row(row) for _, row in frame.iterrows()])
    assert len(CATEGORIES) == 10


def test_sharpe_matches_challenge_formula():
    returns, pred = np.array([0.1, -0.2, 0.3]), np.array([0.5, -0.1, -0.2])
    pnl = returns * pred
    expected = np.sqrt(252) * pnl.mean() / (pnl.std(ddof=1) + 1e-12)
    assert performance(returns, pred)["sharpe"] == expected
