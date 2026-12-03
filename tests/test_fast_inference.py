"""The NumPy fast path must be indistinguishable from the sklearn pipeline it replaces."""
import time

import numpy as np
import pandas as pd
import pytest

from serving import predictor
from serving.predictor import FraudScorer
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES
from src.fast_inference import FastPreprocessor


@pytest.fixture(scope="module")
def scorer(real_sample):
    return FraudScorer(ARTIFACTS_DIR, n_jobs=1)


def sklearn_transform(scorer, X: np.ndarray) -> np.ndarray:
    return scorer.preprocessor.transform(pd.DataFrame(X, columns=RAW_FEATURES)).to_numpy()


def edge_cases(rng) -> np.ndarray:
    """Random rows plus every awkward value the pipeline claims to handle."""
    X = rng.normal(0, 4, size=(200, 30))
    X[:, 0] = rng.uniform(0, 5e5, 200)  # Time, incl. beyond the 48h seen in training
    X[:, 29] = rng.lognormal(3, 2.5, 200)  # Amount, heavy-tailed
    X[0, 5] = np.nan  # missing V
    X[1, 29] = np.nan  # missing Amount
    X[2, 0] = np.nan  # missing Time
    X[3, 29] = -25.0  # negative amount (clipped)
    X[4, 29] = np.inf
    X[5, 0] = np.inf
    X[6, 2] = -np.inf
    X[7, 29] = 1e12
    X[8, 1:29] = np.nan  # every V missing
    X[9, :] = 0.0
    X[10, 7] = 1e9  # extreme V
    X[11, 0] = 1e10  # Time at the schema limit
    return X


def test_fast_transform_matches_sklearn_on_real_rows(scorer, real_sample):
    X = real_sample[RAW_FEATURES].to_numpy(dtype=float)
    np.testing.assert_allclose(scorer._fast.transform(X), sklearn_transform(scorer, X), rtol=0, atol=1e-12)


def test_fast_transform_matches_sklearn_on_edge_cases(scorer):
    X = edge_cases(np.random.default_rng(0))
    np.testing.assert_allclose(scorer._fast.transform(X), sklearn_transform(scorer, X), rtol=0, atol=1e-12)


def test_fast_probabilities_match_the_sklearn_reference_path(scorer, real_sample):
    df = real_sample[RAW_FEATURES]
    np.testing.assert_allclose(scorer.predict_proba(df), scorer.predict_proba_reference(df), rtol=0, atol=1e-12)


def test_edge_case_probabilities_are_finite_and_match_reference(scorer):
    df = pd.DataFrame(edge_cases(np.random.default_rng(1)), columns=RAW_FEATURES)
    fast, ref = scorer.predict_proba(df), scorer.predict_proba_reference(df)
    assert np.isfinite(fast).all() and ((fast >= 0) & (fast <= 1)).all()
    np.testing.assert_allclose(fast, ref, rtol=0, atol=1e-12)


def test_wrong_shape_is_rejected(scorer):
    with pytest.raises(ValueError, match="expected an array"):
        scorer._fast.transform(np.zeros((3, 29)))
    with pytest.raises(ValueError, match="expected an array"):
        scorer._fast.transform(np.zeros(30))


def test_unsupported_pipeline_layout_is_refused(scorer):
    from sklearn.pipeline import Pipeline

    with pytest.raises((ValueError, KeyError, AttributeError)):
        FastPreprocessor.from_pipeline(Pipeline([("features", "passthrough")]))


def test_startup_self_check_falls_back_to_sklearn_if_fast_path_disagrees(monkeypatch, real_sample):
    """If the fast path is ever wrong, the scorer must serve the (slower) correct sklearn result."""
    good = FastPreprocessor.transform
    monkeypatch.setattr(FastPreprocessor, "transform", lambda self, X: good(self, X) + 1.0)  # deliberately corrupted
    broken = FraudScorer(ARTIFACTS_DIR, n_jobs=1)
    assert broken._fast is None  # self-check disabled the fast path
    monkeypatch.undo()
    healthy = FraudScorer(ARTIFACTS_DIR, n_jobs=1)
    df = real_sample[RAW_FEATURES]
    np.testing.assert_allclose(broken.predict_proba(df), healthy.predict_proba(df), rtol=0, atol=1e-12)


def test_fast_path_is_substantially_faster_for_single_rows(scorer, real_sample):
    row = real_sample[RAW_FEATURES].iloc[[0]].to_numpy(dtype=float)
    frame = pd.DataFrame(row, columns=RAW_FEATURES)

    def per_call(fn, n=60):
        fn()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t) / n

    fast = per_call(lambda: scorer.predict_array(row))
    slow = per_call(lambda: scorer.predict_proba_reference(frame))
    assert slow / fast > 3, f"expected a clear speed-up, got only {slow / fast:.1f}x"


def test_module_exposes_probe_check():
    assert hasattr(predictor, "FraudScorer")
