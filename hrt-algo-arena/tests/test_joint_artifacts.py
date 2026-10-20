from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import sessions

ROOT = Path(__file__).resolve().parents[1]


def test_joint_submission_and_validation_artifacts():
    submission_path = ROOT / "predictions_joint_drift.csv"
    if not submission_path.exists():
        pytest.skip("Run finalize_joint.py to build the saved artifacts.")
    submission = pd.read_csv(submission_path)
    assert submission.columns.tolist() == ["headline_id", "pred"]
    assert submission.headline_id.tolist() == list(range(11000, 21000))
    assert np.isfinite(submission.pred).all()
    final = joblib.load(ROOT / "artifacts" / "joint_drift.joblib")
    np.testing.assert_array_equal(final.fit_sessions_, np.arange(1000, 11000))
    observed = sessions.get_oos_data().head(8)
    np.testing.assert_allclose(final.predict_frame(observed), submission.pred.head(8), rtol=1e-12)
    validation = joblib.load(ROOT / "artifacts" / "joint_validation" / "joint.joblib")
    np.testing.assert_array_equal(validation.fit_sessions_, np.arange(1000, 9000))
    holdout = sessions.get_ins_data().iloc[8000:]
    saved = pd.read_csv(ROOT / "reports" / "joint_drift" / "joint_holdout_predictions.csv")
    np.testing.assert_allclose(validation.predict_frame(holdout.drop(columns="returns")), saved.pred, rtol=1e-12)
