"""Robustness helpers: perturbations are exact, and the production path survives them."""
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev
from src import robustness as rb
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, V_COLS


@pytest.fixture()
def frame(real_sample):
    return real_sample[RAW_FEATURES].reset_index(drop=True)


# ----------------------------------------------------------------------------- perturbations
@pytest.mark.parametrize("k", [0, 1, 3, 5])
def test_blank_random_v_blanks_exactly_k_v_features_per_row(frame, k):
    out = rb.blank_random_v(frame, k, np.random.default_rng(0))
    assert (out[V_COLS].isna().sum(axis=1) == k).all()
    pd.testing.assert_frame_equal(out[["Time", "Amount"]], frame[["Time", "Amount"]])  # untouched columns


def test_blank_random_v_does_not_mutate_its_input_and_is_seeded(frame):
    before = frame.copy()
    a = rb.blank_random_v(frame, 3, np.random.default_rng(7))
    b = rb.blank_random_v(frame, 3, np.random.default_rng(7))
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(rb.blank_random_v(frame, 3, np.random.default_rng(8)))


def test_blank_random_v_actually_varies_which_columns_go_missing(frame):
    out = rb.blank_random_v(frame, 1, np.random.default_rng(0))
    assert out[V_COLS].isna().any().sum() > 10  # many different columns hit, not always the same one


def test_blank_features_only_touches_the_named_columns(frame):
    out = rb.blank_features(frame, ["V10", "V4"])
    assert out[["V10", "V4"]].isna().all().all() and out.drop(columns=["V10", "V4"]).equals(frame.drop(columns=["V10", "V4"]))


# ----------------------------------------------------------------------------- experiments on the real scorer
@pytest.fixture(scope="module")
def scorer(real_sample):
    from serving.predictor import FraudScorer

    return FraudScorer(ARTIFACTS_DIR, n_jobs=None)


def test_k0_matches_the_unperturbed_metrics(scorer, real_sample):
    X, y = real_sample[RAW_FEATURES], real_sample["Class"].to_numpy()
    row = rb.evaluate_missing(scorer, X, y, ks=(0,), repeats=1)[0]
    assert row["pr_auc"] == pytest.approx(ev.pr_auc(y, scorer.predict_proba(X)))


def test_more_missing_features_never_make_scores_non_finite(scorer, real_sample):
    X = real_sample[RAW_FEATURES]
    for k in (1, 5):
        assert np.isfinite(scorer.predict_proba(rb.blank_random_v(X, k, np.random.default_rng(0)))).all()


def test_time_shift_does_not_change_scores(scorer, real_sample):
    assert rb.evaluate_time_shift(scorer, real_sample[RAW_FEATURES])["max_abs_score_change"] == 0.0


def test_outlier_cases_stay_finite(scorer, real_sample):
    res = rb.evaluate_outliers(scorer, real_sample[RAW_FEATURES], real_sample["Class"].to_numpy())
    assert res["cases"] and all(c["all_scores_finite"] for c in res["cases"].values())


def test_every_malformed_payload_gets_a_clean_422(real_sample):
    good = {c: float(real_sample.iloc[40][c]) for c in RAW_FEATURES}
    rows = rb.malformed_matrix(good)
    assert len(rows) >= 15
    assert all(r["http_status"] == 422 and r["error"] == "validation_error" for r in rows), rows


def test_figure_is_written(tmp_path):
    rnd = [{"missing_v_features_per_row": k, "pr_auc": 0.8 - 0.05 * k, "recall": 0.7 - 0.04 * k} for k in (0, 1, 2)]
    top = [{"top_features_missing": n, "pr_auc": 0.8 - 0.2 * n, "recall": 0.7 - 0.2 * n} for n in range(3)]
    out = tmp_path / "f.png"
    rb.plot_missing(rnd, top, out)
    assert out.exists() and out.stat().st_size > 5_000


def test_critical_policy_comparison_routes_every_affected_row_to_the_fallback(scorer, real_sample):
    rows = rb.evaluate_critical_policy(scorer, real_sample[RAW_FEATURES], real_sample["Class"].to_numpy())
    assert [r["missing_feature"] for r in rows] == scorer.critical_features
    for r in rows:
        assert r["rows_routed_to_fallback"] == len(real_sample)  # the feature is blanked in every row
        for key in ("imputed_model", "policy_fallback", "unperturbed_model"):
            assert 0 <= r[key]["recall"] <= 1 and 0 <= r[key]["precision"] <= 1 and r[key]["alerts_per_10k"] >= 0
