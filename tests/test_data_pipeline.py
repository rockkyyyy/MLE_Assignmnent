"""Phase 1 tests: the split is strictly temporal and preprocessing never learns from val/test."""
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    MODEL_FEATURES,
    PREPROCESSOR_PATH,
    RAW_CSV,
    V_COLS,
    fit_preprocessor,
    split_xy,
    temporal_split,
)


def _scaler(pre):
    return pre.named_steps["columns"].named_transformers_["v"].named_steps["scale"]


def _imputer(pre):
    return pre.named_steps["columns"].named_transformers_["v"].named_steps["impute"]


# ---------------------------------------------------------------- splitting
def test_split_is_strictly_temporal(raw_df):
    s = temporal_split(raw_df)
    assert s.train["Time"].max() < s.val["Time"].min()
    assert s.val["Time"].max() < s.test["Time"].min()
    assert s.train["Time"].max() < s.train_end <= s.val["Time"].min()


def test_split_covers_every_row_exactly_once(raw_df):
    s = temporal_split(raw_df)
    ids = np.concatenate([s.train.index, s.val.index, s.test.index])
    assert len(ids) == len(raw_df)
    assert len(set(ids)) == len(raw_df)  # no row appears in two partitions


def test_split_fractions_are_close_to_60_20_20(raw_df):
    s = temporal_split(raw_df)
    n = len(raw_df)
    assert len(s.train) / n == pytest.approx(0.6, abs=0.02)
    assert len(s.val) / n == pytest.approx(0.2, abs=0.02)
    assert len(s.test) / n == pytest.approx(0.2, abs=0.02)


def test_unsorted_input_is_still_split_chronologically(raw_df):
    shuffled = raw_df.sample(frac=1.0, random_state=1)
    s = temporal_split(shuffled)
    assert s.train["Time"].max() < s.val["Time"].min()
    assert s.val["Time"].max() < s.test["Time"].min()


@pytest.mark.parametrize("train_frac,val_frac", [(0.0, 0.2), (0.6, 0.0), (0.8, 0.3), (1.2, 0.1)])
def test_invalid_fractions_are_rejected(raw_df, train_frac, val_frac):
    with pytest.raises(ValueError):
        temporal_split(raw_df, train_frac, val_frac)


# ---------------------------------------------------------------- leakage safeguards
def test_preprocessor_statistics_come_from_train_only(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    np.testing.assert_allclose(_scaler(pre).mean_, s.train[V_COLS].mean().to_numpy())
    # and they are NOT the full-dataset statistics (the fixture drifts, so these differ clearly)
    assert not np.allclose(_scaler(pre).mean_, raw_df[V_COLS].mean().to_numpy(), atol=0.1)


def test_transform_never_changes_fitted_state(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    before = copy.deepcopy((_scaler(pre).mean_, _scaler(pre).scale_, _imputer(pre).statistics_))
    pre.transform(split_xy(s.val)[0])
    pre.transform(split_xy(s.test)[0])
    after = (_scaler(pre).mean_, _scaler(pre).scale_, _imputer(pre).statistics_)
    for b, a in zip(before, after):
        np.testing.assert_array_equal(b, a)


def test_output_columns_are_stable_across_partitions(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    for part in (s.train, s.val, s.test):
        out = pre.transform(split_xy(part)[0])
        assert list(out.columns) == MODEL_FEATURES
        assert not out.isna().any().any()


# ---------------------------------------------------------------- robustness of the transform
def test_missing_values_are_imputed_with_the_train_median(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    X = split_xy(s.val)[0].head(3).copy()
    X.loc[X.index[0], "V1"] = np.nan
    out = pre.transform(X)
    expected = (s.train["V1"].median() - _scaler(pre).mean_[0]) / _scaler(pre).scale_[0]
    assert out["V1"].iloc[0] == pytest.approx(expected)


def test_extreme_and_infinite_values_stay_finite(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    X = split_xy(s.val)[0].head(3).copy()
    X.loc[X.index[0], "Amount"] = 1e12
    X.loc[X.index[1], "Amount"] = np.inf
    X.loc[X.index[2], "Amount"] = -50.0  # negative amount is clipped, not crashed on
    out = pre.transform(X)
    assert np.isfinite(out.to_numpy()).all()


def test_missing_required_column_raises(raw_df):
    s = temporal_split(raw_df)
    pre = fit_preprocessor(split_xy(s.train)[0])
    with pytest.raises(ValueError, match="missing required columns"):
        pre.transform(split_xy(s.val)[0].drop(columns=["Amount"]))


# ---------------------------------------------------------------- artifact round-trip (regression)
@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw dataset not downloaded (run src/fetch_data.py)")
def test_cli_artifact_loads_in_a_fresh_process():
    """Regression: running the CLI as __main__ once pickled `__main__.FeatureBuilder`, which the
    API (a different process) could not load. Run the real CLI, then load its artifact elsewhere."""
    root = RAW_CSV.parents[2]
    run = subprocess.run([sys.executable, "-m", "src.data_pipeline"], cwd=root, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert b"__main__" not in PREPROCESSOR_PATH.read_bytes()
    code = (
        "import joblib, pandas as pd;"
        "pre = joblib.load('artifacts/preprocessor.joblib');"
        "X = pd.read_csv('data/raw/creditcard.csv', nrows=5);"
        "print(pre.transform(X).shape[1])"
    )
    load = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(root)})
    assert load.returncode == 0, load.stderr
    assert load.stdout.strip() == str(len(MODEL_FEATURES))
