"""Phase 2 tests: metric + threshold logic verified against hand-computed answers."""
import numpy as np
import pytest

from src import evaluate as ev

# 3 frauds among 8 transactions. Walking the threshold down gives, at each score:
#   t=0.9: TP1 FP0 -> P=1.00 R=1/3 | t=0.8: TP2 FP0 -> P=1.00 R=2/3 | t=0.7: TP2 FP1 -> P=0.67 R=2/3
#   t=0.6: TP3 FP1 -> P=0.75 R=1   | t=0.5: TP3 FP2 -> P=0.60 R=1
Y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
AMOUNT = np.array([100.0, 50.0, 10.0, 50.0, 5.0, 5.0, 5.0, 5.0])


def test_pick_threshold_takes_lowest_threshold_meeting_precision_floor():
    th = ev.pick_threshold(Y, S, min_precision=0.7)
    assert th["threshold"] == pytest.approx(0.6)  # recall 1.0 with precision 0.75
    assert th["constraint_met"] and th["val_recall"] == pytest.approx(1.0)


def test_stricter_precision_floor_gives_higher_threshold_and_lower_recall():
    th = ev.pick_threshold(Y, S, min_precision=0.9)
    assert th["threshold"] == pytest.approx(0.8)
    assert th["val_recall"] == pytest.approx(2 / 3)


def test_unattainable_precision_floor_falls_back_and_is_flagged():
    y = np.array([0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6])  # best possible precision is 0.5
    th = ev.pick_threshold(y, s, min_precision=0.95)
    assert th["constraint_met"] is False and "fallback" in th["rule"]


def test_metrics_at_threshold_match_hand_computation():
    m = ev.metrics_at_threshold(Y, S, thr=0.6, amount=AMOUNT)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 0, 4)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(2 * 0.75 / 1.75)
    assert m["false_positive_rate"] == pytest.approx(1 / 5)
    assert m["alerts_per_10k_txn"] == pytest.approx(5000.0)  # 4 alerts / 8 transactions
    assert m["fraud_value_caught_pct"] == pytest.approx(100.0)


def test_fraud_value_caught_weights_by_amount_not_count():
    m = ev.metrics_at_threshold(Y, S, thr=0.85, amount=AMOUNT)  # only the 100-unit fraud is flagged
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["fraud_value_caught_pct"] == pytest.approx(100 * 100 / 200)


def test_no_alerts_gives_zero_precision_not_a_crash():
    m = ev.metrics_at_threshold(Y, S, thr=0.99)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["alerts_per_10k_txn"] == 0.0


def test_recall_at_precision():
    assert ev.recall_at_precision(Y, S, 0.9) == pytest.approx(2 / 3)
    assert ev.recall_at_precision(Y, S, 0.7) == pytest.approx(1.0)


def test_constant_scores_give_no_skill_pr_auc_equal_to_prevalence():
    y = np.array([0] * 997 + [1] * 3)
    assert ev.pr_auc(y, np.full(1000, 0.003)) == pytest.approx(0.003)


# ---------------------------------------------------------------- bootstrap
@pytest.fixture()
def informative_scores():
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.05).astype(int)
    s = np.clip(0.5 * y + rng.normal(0.25, 0.2, size=4000), 0, 1)
    return y, s


def test_bootstrap_ci_brackets_the_point_estimate(informative_scores):
    y, s = informative_scores
    ci = ev.bootstrap_ci(y, s, thr=0.5, n_boot=200, seed=0)
    point = ev.pr_auc(y, s)
    assert ci["pr_auc"][0] <= point <= ci["pr_auc"][1]
    for lo, hi in ci.values():
        assert 0.0 <= lo <= hi <= 1.0


def test_bootstrap_is_reproducible_for_a_given_seed(informative_scores):
    y, s = informative_scores
    assert ev.bootstrap_ci(y, s, 0.5, n_boot=50, seed=7) == ev.bootstrap_ci(y, s, 0.5, n_boot=50, seed=7)


def test_paired_bootstrap_detects_a_clearly_better_model(informative_scores):
    y, good = informative_scores
    noise = np.random.default_rng(2).random(len(y))
    d = ev.paired_bootstrap_pr_auc_diff(y, good, noise, n_boot=100, seed=0)
    assert d["ci95"][0] > 0 and d["share_of_resamples_a_better"] == 1.0
