"""Checks for future leakage, model reproducibility, and submission integrity."""

import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from prediction_pattern_model import NormalizedPositionModel
from sector_drift_model.data import load_sessions

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "prediction_patterns"
ARTIFACTS = ROOT / "artifacts" / "prediction_patterns"


@pytest.fixture(scope="module")
def inputs():
    return load_sessions()


@pytest.fixture(scope="module")
def checkpoint():
    path = ARTIFACTS / "validation.joblib"
    if not path.exists():
        pytest.skip("Run train_prediction_patterns.py first.")
    return joblib.load(path)


def test_prediction_ignores_future_prices_future_news_targets_and_session_ids(inputs, checkpoint):
    frame = inputs.iloc[8000:8006].copy(deep=True)
    poisoned = copy.deepcopy(frame)
    for field in ("open", "high", "low", "close"):
        poisoned[field] = [np.r_[prices, np.full(50, np.nan)] for prices in frame[field]]
    poisoned["headlines"] = [list(news) + ["Unknown Systems reports record quarterly revenue of $999B"] for news in frame.headlines]
    poisoned["headline_bars"] = [list(bars) + [50] for bars in frame.headline_bars]
    poisoned["returns"] = np.arange(len(frame)) * 10000
    poisoned.index = np.arange(len(frame)) + 1_000_000
    np.testing.assert_allclose(checkpoint.predict(poisoned), checkpoint.predict(frame), rtol=1e-12)
    np.testing.assert_allclose(checkpoint.expected_returns(poisoned), checkpoint.expected_returns(frame), rtol=1e-12)


def test_batch_single_row_and_serialized_predictions_agree(inputs, checkpoint):
    frame = inputs.iloc[8000:8005].drop(columns="returns")
    np.testing.assert_allclose(checkpoint.predict(frame), [checkpoint.predict_row(row) for _, row in frame.iterrows()], rtol=1e-12)
    saved = pd.read_csv(REPORTS / "holdout_predictions.csv").set_index("session").loc[frame.index]
    np.testing.assert_allclose(checkpoint.predict(frame), saved.selected_position, rtol=1e-11)
    np.testing.assert_allclose(checkpoint.expected_returns(frame), saved.selected_return, rtol=1e-10, atol=1e-15)


def test_validation_checkpoint_excludes_holdout_and_final_refits_all_labels(checkpoint):
    assert set(checkpoint.estimator.fit_sessions_) == set(range(1000, 9000))
    if hasattr(checkpoint.estimator, "effect_fit_sessions_"):
        assert set(checkpoint.estimator.effect_fit_sessions_) == set(range(1000, 9000))
    final = joblib.load(ARTIFACTS / "final.joblib")
    assert set(final.estimator.fit_sessions_) == set(range(1000, 11000))


def test_selected_specification_matches_development_cv():
    if not (REPORTS / "metrics.json").exists():
        pytest.skip("Run training first.")
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    scores = pd.read_csv(REPORTS / "cv_comparison.csv")
    assert metrics["selected_name"] == scores.iloc[0].model
    assert len(scores) == 20
    oof = pd.read_csv(REPORTS / "development_oof_positions.csv")
    assert len(oof) == 8000 and oof.session.is_unique
    assert not oof.isna().any().any()
    assert oof.groupby("fold").size().tolist() == [1600] * 5


def test_new_submission_matches_saved_model_and_preserves_original():
    if not (REPORTS / "metrics.json").exists():
        pytest.skip("Run training first.")
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    original_hash = hashlib.sha256((ROOT / "predictions.csv").read_bytes()).hexdigest()
    assert original_hash == metrics["original_submission_sha256"]
    submission = pd.read_csv(ROOT / "predictions_pattern_model.csv")
    assert submission.columns.tolist() == ["headline_id", "pred"]
    assert submission.headline_id.tolist() == list(range(11000, 21000))
    assert np.isfinite(submission.pred).all()
    final = joblib.load(ARTIFACTS / "final.joblib")
    oos = load_sessions(oos=True).iloc[:8]
    np.testing.assert_allclose(submission.pred.iloc[:8], final.predict(oos), rtol=1e-11)
    raw = pd.read_csv(ROOT / "predictions_pattern_model_returns.csv")
    np.testing.assert_allclose(raw.pred.iloc[:8], final.expected_returns(oos), rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan])
def test_invalid_position_normalization_is_rejected(scale):
    with pytest.raises(ValueError, match="finite and positive"):
        NormalizedPositionModel(None, scale)
