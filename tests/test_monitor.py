"""Drift monitor: statistics are right, thresholds behave, and the decision rule does what it says."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from src import monitor as m
from src.data_pipeline import ARTIFACTS_DIR, RAW_CSV, V_COLS

TOP = ["V1", "V2", "V3", "V4", "V5"]


def make_window(n, seed, **shifts) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0, 1, (n, len(V_COLS))), columns=V_COLS)
    df["Amount"] = rng.lognormal(3, 1, n)
    for col, delta in shifts.items():
        df[col] = df[col] + delta
    return df


@pytest.fixture(scope="module")
def reference():
    train = make_window(40_000, seed=0)
    scores = np.random.default_rng(1).beta(0.2, 20, 20_000)
    return m.build_reference(train, scores, threshold=float(np.quantile(scores, 0.99)), top_features=TOP)


# ----------------------------------------------------------------------------- statistics
def test_psi_of_identical_distributions_is_zero():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    assert m.psi(p, p) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_a_hand_computed_value_and_is_symmetric():
    ref, cur = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)  # = 0.27465...
    assert m.psi(ref, cur) == pytest.approx(expected) == pytest.approx(0.27465, abs=1e-5)
    assert m.psi(cur, ref) == pytest.approx(m.psi(ref, cur))


def test_psi_floors_empty_bins_instead_of_returning_inf():
    v = m.psi(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5]))
    assert np.isfinite(v) and v > 0


def test_bin_edges_are_unique_for_heavily_tied_features():
    x = np.concatenate([np.zeros(7000), np.random.default_rng(0).uniform(1, 10, 3000)])
    edges = m.bin_edges(x)
    assert len(edges) == len(set(edges)) and len(edges) < 9  # ties collapse bins, no duplicate edges


def test_proportions_sum_to_one_and_are_roughly_uniform_on_the_reference():
    x = np.random.default_rng(0).normal(size=50_000)
    p = m.proportions(x, m.bin_edges(x))
    assert p.sum() == pytest.approx(1.0) and np.allclose(p, 0.1, atol=0.005)


def test_ks_distance_agrees_with_scipy():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(0, 1, 50_000), rng.normal(0.3, 1, 20_000)
    q = np.quantile(ref, np.linspace(0, 1, m.N_KS_QUANTILES + 1))
    assert m.ks_distance(cur, q) == pytest.approx(ks_2samp(ref, cur).statistic, abs=0.01)
    assert m.ks_distance(rng.normal(0, 1, 20_000), q) < 0.03  # same distribution -> small


def test_time_is_not_monitored():
    assert "Time" not in m.MONITORED and set(m.MONITORED) == {*V_COLS, "Amount"}


# ----------------------------------------------------------------------------- reference artifact
def test_reference_is_json_serialisable_aggregate_only_and_small(reference):
    text = json.dumps(reference)
    assert len(text) < 400_000
    assert set(reference["features"]["V1"]) == {"edges", "proportions", "ks_quantiles", "mean", "std"}
    assert reference["score"]["expected_flag_rate"] == pytest.approx(0.01, abs=0.002)


# ----------------------------------------------------------------------------- decision rule
def test_in_distribution_window_is_ok(reference):
    res = m.evaluate_window(reference, make_window(5000, seed=11))
    assert res["status"] == "ok" and res["n_features_alert"] == 0 and res["reasons"] == []
    assert res["retrain_candidate"] is False


def test_small_window_is_flagged_insufficient_not_judged(reference):
    assert m.evaluate_window(reference, make_window(500, seed=1))["status"] == "insufficient_data"


def test_big_shift_in_a_top_feature_warns_and_nominates_a_retrain(reference):
    """Input drift alone is not an alert (the model's behaviour is unchanged) - but it is a retrain candidate."""
    res = m.evaluate_window(reference, make_window(5000, seed=12, V1=1.5))
    assert res["features"]["V1"]["severity"] == "alert"
    assert res["status"] == "warn" and res["retrain_candidate"] is True
    assert any("top-5" in r for r in res["reasons"])


def test_one_non_top_feature_drifting_only_warns(reference):
    res = m.evaluate_window(reference, make_window(5000, seed=13, V20=1.5))
    assert res["features"]["V20"]["severity"] == "alert" and res["status"] == "warn"
    assert res["retrain_candidate"] is False  # one severe feature, and not one the model leans on


def test_three_non_top_features_drifting_is_a_retrain_candidate(reference):
    res = m.evaluate_window(reference, make_window(5000, seed=14, V20=1.5, V21=1.5, V22=1.5))
    assert res["n_features_alert"] == 3 and res["status"] == "warn" and res["retrain_candidate"] is True


def test_mild_shift_is_a_warning_not_an_alert(reference):
    # A 0.3-sigma shift: theory gives PSI ~ 0.09 and KS D ~ 0.12 -> above the KS warn line, far below alert.
    res = m.evaluate_window(reference, make_window(8000, seed=15, V25=0.3))
    assert res["features"]["V25"]["severity"] == "warn" and res["status"] == "warn"
    assert res["features"]["V25"]["psi"] < m.PSI_ALERT and res["features"]["V25"]["ks"] < m.KS_ALERT


def test_missing_values_are_a_data_quality_signal(reference):
    df = make_window(5000, seed=16)
    df.loc[df.sample(frac=0.05, random_state=0).index, "V15"] = np.nan  # 5% missing
    res = m.evaluate_window(reference, df)
    assert res["features"]["V15"]["missing_rate"] == pytest.approx(0.05, abs=0.005)
    assert res["features"]["V15"]["severity"] == "warn" and res["status"] == "warn"
    df.loc[df.sample(frac=0.15, random_state=1).index, "V15"] = np.nan  # ~19% missing now
    assert m.evaluate_window(reference, df)["features"]["V15"]["severity"] == "alert"


def test_score_distribution_drift_is_an_alert(reference):
    drifted = np.random.default_rng(2).beta(0.5, 8, 5000)  # much more mass at high scores
    res = m.evaluate_window(reference, make_window(5000, seed=17), scores=drifted)
    assert res["score"]["psi"] >= m.PSI_ALERT and res["status"] == "alert" and res["retrain_candidate"] is True


def test_a_top_feature_going_mostly_missing_is_an_alert(reference):
    df = make_window(5000, seed=20)
    df.loc[df.sample(frac=0.15, random_state=2).index, "V3"] = np.nan  # V3 is one of the model's top features
    res = m.evaluate_window(reference, df)
    assert res["status"] == "alert" and any("missing" in r and "V3" in r for r in res["reasons"])


def test_a_top_feature_stuck_at_a_constant_is_an_alert_not_just_drift(reference):
    """A silent upstream break: the feature still 'arrives' but carries no information."""
    res = m.evaluate_window(reference, make_window(5000, seed=22).assign(V2=0.0))  # V2 is a top feature in this fixture
    assert res["features"]["V2"]["std_ratio"] == 0 and res["status"] == "alert"
    assert any("collapsed" in r for r in res["reasons"])


def test_a_non_top_feature_stuck_at_a_constant_is_only_a_warning(reference):
    res = m.evaluate_window(reference, make_window(5000, seed=23).assign(V20=3.0))
    assert res["features"]["V20"]["severity"] == "alert" and res["status"] == "warn"


def test_flag_rate_is_not_judged_when_the_window_is_too_small_to_expect_alerts(reference):
    small = 1500  # ~15 expected alerts at 1% -> below the 20-alert minimum, so counting them would be noise
    scores = np.random.default_rng(5).beta(0.2, 20, small)
    scores[:60] = reference["score"]["threshold"] + 1e-3  # 4% flagged: 4x expected
    res = m.evaluate_window(reference, make_window(small, seed=21), scores=scores)
    assert "skipped" in res["score"]["flag_rate_check"]
    assert not any("alert rate" in r for r in res["reasons"])


def test_alert_rate_outside_the_band_escalates_even_if_scores_look_similar(reference):
    scores = np.random.default_rng(3).beta(0.2, 20, 5000)
    thr = reference["score"]["threshold"]
    scores[:150] = thr + 1e-3  # 3% flagged vs ~1% expected -> ratio ~3x
    res = m.evaluate_window(reference, make_window(5000, seed=18), scores=scores)
    assert res["score"]["flag_rate_ratio"] > m.FLAG_RATE_BAND[1] and res["status"] == "alert"
    assert any("alert rate" in r for r in res["reasons"]) and "flag_rate_check" not in res["score"]


def test_healthy_scores_and_features_stay_ok(reference):
    scores = np.random.default_rng(4).beta(0.2, 20, 8000)
    res = m.evaluate_window(reference, make_window(8000, seed=19), scores=scores)
    assert res["status"] == "ok", res["reasons"]


def test_false_alarm_rate_on_in_distribution_windows_is_zero(reference):
    statuses = [m.evaluate_window(reference, make_window(4000, seed=100 + i))["status"] for i in range(25)]
    assert statuses.count("ok") == 25


# ----------------------------------------------------------------------------- real artifacts / CLI
needs_artifacts = pytest.mark.skipif(
    not ((ARTIFACTS_DIR / "reference_stats.json").exists() and RAW_CSV.exists()),
    reason="run `python -m src.monitor build` first")


@needs_artifacts
def test_real_reference_matches_the_deployed_model():
    ref = m.load_reference()
    thr = json.loads((ARTIFACTS_DIR / "threshold.json").read_text())["threshold"]
    assert ref["score"]["threshold"] == pytest.approx(thr, abs=1e-12)
    assert ref["top_features"] == m.top_monitored_features(joblib.load(ARTIFACTS_DIR / "model.joblib"))
    assert set(ref["features"]) == set(m.MONITORED)


@needs_artifacts
def test_cli_check_reports_status_via_exit_code(tmp_path):
    from src.data_pipeline import load_raw, temporal_split

    val = temporal_split(load_raw()).val.head(3000)
    val.to_csv(tmp_path / "w.csv", index=False)
    assert m.main(["check", "--input", str(tmp_path / "w.csv")]) in (0, 10, 20)
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    assert m.main(["check", "--input", str(tmp_path / "bad.csv")]) == 1
    assert m.main(["check", "--input", str(tmp_path / "missing.csv")]) == 1
