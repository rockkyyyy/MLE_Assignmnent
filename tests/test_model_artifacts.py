"""Phase 2 integration tests: the SAVED artifacts load in a fresh state and score correctly."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev
from src.data_pipeline import ARTIFACTS_DIR, MODEL_FEATURES, PREPROCESSOR_PATH, RAW_CSV, RAW_FEATURES, REPORTS_DIR

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
META_PATH = ARTIFACTS_DIR / "threshold.json"

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and META_PATH.exists() and RAW_CSV.exists()),
    reason="run `python src/fetch_data.py` and `python -m src.train` first",
)


@pytest.fixture(scope="module")
def artifacts():
    return joblib.load(PREPROCESSOR_PATH), joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


def test_metadata_is_consistent_with_code(artifacts):
    _, _, meta = artifacts
    assert meta["raw_features"] == RAW_FEATURES
    assert meta["model_features"] == MODEL_FEATURES
    assert 0.0 < meta["threshold"] < 1.0
    assert 0.0 < meta["train_fraud_rate"] < 0.01


def test_metadata_contains_no_test_set_numbers(artifacts):
    """The serving metadata is built from validation + train only (no test leakage)."""
    _, _, meta = artifacts
    assert not [k for k in meta if "test" in k.lower()]


def test_model_scores_raw_rows_into_valid_probabilities(artifacts):
    pre, model, _ = artifacts
    X = pd.read_csv(RAW_CSV, nrows=500)[RAW_FEATURES]
    p = model.predict_proba(pre.transform(X))[:, 1]
    assert p.shape == (500,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_model_expects_the_preprocessor_output_columns(artifacts):
    _, model, _ = artifacts
    assert list(model.booster_.feature_name()) == MODEL_FEATURES


def test_scoring_is_deterministic(artifacts):
    pre, model, _ = artifacts
    X = pre.transform(pd.read_csv(RAW_CSV, nrows=200)[RAW_FEATURES])
    np.testing.assert_array_equal(model.predict_proba(X), model.predict_proba(X))


def test_saved_artifacts_reproduce_the_metrics_recorded_at_training_time():
    """Re-scoring the test split from the files on disk must match reports/metrics.json exactly."""
    recorded = json.loads((REPORTS_DIR / "metrics.json").read_text())["models"]["LightGBM"]["test"]
    again = ev.evaluate_saved()
    assert again["pr_auc"] == pytest.approx(recorded["pr_auc"], abs=1e-9)
    assert again["at_operating_threshold"]["tp"] == recorded["at_operating_threshold"]["tp"]
    assert again["at_operating_threshold"]["fp"] == recorded["at_operating_threshold"]["fp"]
