"""Degraded-mode scoring: the rule is fitted on train only, is honest, and never raises."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import fallback
from src.data_pipeline import ARTIFACTS_DIR, V_COLS
from src.fallback import FALLBACK_FILE, FallbackScorer, evaluate_fallback, fit_fallback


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
