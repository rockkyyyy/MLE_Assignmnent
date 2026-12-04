"""Degraded-mode scoring: the rule is fitted on train only, is honest, and never raises."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import fallback
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, V_COLS
from src.fallback import (
    CRITICAL_FILE,
    FALLBACK_FILE,
    FallbackScorer,
    evaluate_fallback,
    find_critical_features,
    fit_fallback,
)


@pytest.fixture()
def synthetic():
    """V3 is the only informative feature (frauds have LOW V3); the rest is noise."""
    rng = np.random.default_rng(0)
    n = 6000
    y = (rng.random(n) < 0.05).astype(int)
    X = pd.DataFrame(rng.normal(0, 1, (n, len(V_COLS))), columns=V_COLS)
    X["Amount"] = rng.lognormal(3, 1, n)
    X["V3"] = rng.normal(0, 1, n) - 4.0 * y
    return X, y


def test_fit_picks_the_informative_feature_and_direction(synthetic):
    X, y = synthetic
    rule = fit_fallback(X, y)
    assert rule["feature"] == "V3" and rule["direction"] == -1  # low values are suspicious
    assert rule["p_hit"] > 10 * rule["p_miss"]
    assert rule["train_precision"] >= rule["min_precision"]
    assert "V3 <=" in rule["rule"]


def test_probabilities_are_train_frequencies_between_0_and_1(synthetic):
    X, y = synthetic
    rule = fit_fallback(X, y)
    assert 0 < rule["p_miss"] < rule["p_hit"] <= 1


def test_score_fires_on_suspicious_value_and_not_on_normal(synthetic):
    X, y = synthetic
    fb = FallbackScorer(prior=float(y.mean()), rule=fit_fallback(X, y))
    p_hit, hit, mode = fb.score({"V3": -6.0})
    assert hit is True and mode == "fallback_rule" and p_hit == fb.rule["p_hit"]
    p_miss, hit, mode = fb.score({"V3": 1.0})
    assert hit is False and mode == "fallback_rule" and p_miss == fb.rule["p_miss"]


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_unusable_rule_feature_falls_to_the_prior(synthetic, bad):
    X, y = synthetic
    fb = FallbackScorer(prior=0.0021, rule=fit_fallback(X, y))
    assert fb.score({"V3": bad}) == (0.0021, False, "fallback_prior")
    assert fb.score({}) == (0.0021, False, "fallback_prior")  # feature absent entirely


def test_no_rule_means_prior_only():
    assert FallbackScorer(prior=0.002).score({"V3": -9.0}) == (0.002, False, "fallback_prior")


def test_load_never_raises_on_missing_or_corrupt_file(tmp_path):
    assert FallbackScorer.load(tmp_path, prior=0.002).rule is None  # missing
    (tmp_path / FALLBACK_FILE).write_text("{ not json")
    assert FallbackScorer.load(tmp_path, prior=0.002).rule is None  # corrupt
    (tmp_path / FALLBACK_FILE).write_text(json.dumps({"feature": "V3"}))  # wrong shape
    assert FallbackScorer.load(tmp_path, prior=0.002).rule is None


def test_evaluate_fallback_counts_are_consistent(synthetic):
    X, y = synthetic
    rule = fit_fallback(X, y)
    ev = evaluate_fallback(rule, X, y)
    assert ev["tp"] + ev["fn"] == int(y.sum())
    assert ev["precision"] == pytest.approx(ev["tp"] / (ev["tp"] + ev["fp"]))
    assert 0 <= ev["recall"] <= 1 and math.isfinite(ev["alerts_per_10k_txn"])


# ------------------------------------------------------------ the artifact produced by `python -m src.fallback`
@pytest.mark.skipif(not (ARTIFACTS_DIR / FALLBACK_FILE).exists(), reason="run `python -m src.fallback` first")
def test_saved_rule_is_sane_and_has_no_test_set_numbers():
    rule = json.loads((ARTIFACTS_DIR / FALLBACK_FILE).read_text())
    assert rule["feature"] in [*V_COLS, "Amount"] and rule["direction"] in (-1, 1)
    assert 0 < rule["p_miss"] < rule["p_hit"] <= 1
    assert not [k for k in rule if "test" in k.lower() or "val" in k.lower()]  # fitted on train alone


# ------------------------------------------------------------ critical features
def test_find_critical_features_flags_only_the_feature_the_model_depends_on(synthetic):
    X, y = synthetic
    v3 = RAW_FEATURES.index("V3")
    X = X.assign(Time=0.0)[RAW_FEATURES]
    # A toy "model" that scores purely from V3 (low V3 = fraud): V3 is critical, everything else is not.
    toy = lambda A: np.where(np.isnan(A[:, v3]), 0.5, 1 / (1 + np.exp(2 * A[:, v3])))  # noqa: E731
    res = find_critical_features(toy, X, y, rel_drop=0.15)
    assert res["features"] == ["V3"]
    others = max(v["relative_drop"] for f, v in res["per_feature"].items() if f != "V3")
    assert res["per_feature"]["V3"]["relative_drop"] > 0.15 > others
    assert res["evaluated_on"] == "validation" and res["baseline_pr_auc"] > 0.3


def test_stricter_threshold_can_empty_the_critical_list(synthetic):
    X, y = synthetic
    v3 = RAW_FEATURES.index("V3")
    toy = lambda A: 1 / (1 + np.exp(2 * np.nan_to_num(A[:, v3], nan=0.0)))  # noqa: E731
    res = find_critical_features(toy, X.assign(Time=0.0)[RAW_FEATURES], y, rel_drop=0.999)
    assert res["features"] == []


def test_score_matrix_matches_the_row_by_row_score(synthetic):
    X, y = synthetic
    fb = FallbackScorer(prior=0.003, rule=fit_fallback(X, y))
    M = X.assign(Time=0.0)[RAW_FEATURES].to_numpy(dtype=float).copy()[:300]
    col = RAW_FEATURES.index(fb.rule["feature"])
    M[5, col], M[6, col], M[7, col] = np.nan, np.inf, -np.inf  # unusable values -> prior
    proba, flag, mode = fb.score_matrix(M, RAW_FEATURES)
    for i, row in enumerate(M):
        p, f, m_ = fb.score(dict(zip(RAW_FEATURES, row)))
        assert (proba[i], bool(flag[i]), mode[i]) == (p, f, m_)
    assert list(mode[5:8]) == ["fallback_prior"] * 3


def test_score_matrix_without_a_rule_is_all_prior():
    p, f, m_ = FallbackScorer(prior=0.002).score_matrix(np.zeros((4, len(RAW_FEATURES))), RAW_FEATURES)
    assert (p == 0.002).all() and not f.any() and set(m_) == {"fallback_prior"}


@pytest.mark.skipif(not (ARTIFACTS_DIR / CRITICAL_FILE).exists(), reason="run `python -m src.fallback` first")
def test_saved_critical_features_are_sane_and_come_from_validation_only():
    c = json.loads((ARTIFACTS_DIR / CRITICAL_FILE).read_text())
    assert c["evaluated_on"] == "validation" and "V10" in c["features"] and set(c["features"]) <= set(V_COLS)
    assert 0.5 < c["baseline_pr_auc"] <= 1 and all(0 <= v["pr_auc_when_missing"] <= 1 for v in c["per_feature"].values())
    assert not [k for k in c if "test" in k.lower()]
