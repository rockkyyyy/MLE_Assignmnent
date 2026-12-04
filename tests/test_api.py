"""Phase 3 tests for the online path: schema validation, inference integrity, failure behaviour."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.predictor import FraudScorer, validate_frame
from serving.schemas import AMOUNT_MAX, MAX_MISSING_V
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, V_COLS


@pytest.fixture(scope="module")
def client(request):
    request.getfixturevalue("real_sample")  # triggers the skip when artifacts/dataset are absent
    with TestClient(create_app()) as c:
        yield c


def payload(row, **overrides) -> dict:
    d = {c: float(row[c]) for c in RAW_FEATURES}
    d.update(overrides)
    return d


@pytest.fixture()
def good(real_sample) -> dict:
    return payload(real_sample.iloc[30])  # a legit row


# ----------------------------------------------------------------------------- /health
def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"].startswith("lightgbm-") and 0 < body["decision_threshold"] < 1


# ----------------------------------------------------------------------------- /predict: happy path
def test_predict_returns_consistent_decision(client, good):
    r = client.post("/predict", json={**good, "transaction_id": "tx-123"})
    assert r.status_code == 200
    b = r.json()
    assert b["transaction_id"] == "tx-123"
    assert 0.0 <= b["fraud_probability"] <= 1.0
    assert b["is_fraud"] == (b["fraud_probability"] >= b["decision_threshold"])
    assert b["imputed_features"] == [] and b["degraded"] is False and b["scoring_mode"] == "model"


def test_api_matches_direct_scoring_exactly(client, real_sample):
    """No training/serving skew: HTTP path and the shared scorer give identical probabilities."""
    scorer = FraudScorer(ARTIFACTS_DIR)
    rows = real_sample.iloc[::5]  # 20 rows, mixed fraud/legit
    via_api = [client.post("/predict", json=payload(r)).json()["fraud_probability"] for _, r in rows.iterrows()]
    direct = scorer.predict_proba(rows[RAW_FEATURES])
    np.testing.assert_allclose(via_api, direct, rtol=0, atol=1e-12)


def test_model_separates_fraud_from_legit_on_real_rows(real_sample):
    """Inference-integrity sanity check on held-out data (not a performance claim)."""
    p = FraudScorer(ARTIFACTS_DIR).predict_proba(real_sample[RAW_FEATURES])
    is_fraud = real_sample["Class"].to_numpy() == 1
    assert np.median(p[is_fraud]) > 0.5 > 0.05 > np.median(p[~is_fraud])


def test_extreme_but_in_range_values_are_scored(client, good):
    r = client.post("/predict", json={**good, "Amount": 999_999.0, "V1": 900.0, "V2": -900.0})
    assert r.status_code == 200
    assert 0.0 <= r.json()["fraud_probability"] <= 1.0


# ----------------------------------------------------------------------------- missing values
def test_null_and_absent_v_features_are_imputed_and_reported(client, good):
    body = {k: v for k, v in good.items() if k != "V5"}  # absent
    body["V3"] = None  # explicit null
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["imputed_features"] == ["V3", "V5"]


def test_too_many_missing_v_features_rejected(client, good):
    ok = {**good, **{f"V{i}": None for i in range(1, MAX_MISSING_V + 1)}}
    assert client.post("/predict", json=ok).status_code == 200  # exactly at the limit
    too_many = {**good, **{f"V{i}": None for i in range(1, MAX_MISSING_V + 2)}}
    assert client.post("/predict", json=too_many).status_code == 422


# ----------------------------------------------------------------------------- malformed payloads
BAD = {
    "missing Time": lambda d: {k: v for k, v in d.items() if k != "Time"},
    "missing Amount": lambda d: {k: v for k, v in d.items() if k != "Amount"},
    "negative Amount": lambda d: {**d, "Amount": -5.0},
    "Amount above limit": lambda d: {**d, "Amount": 1e12},
    "negative Time": lambda d: {**d, "Time": -1.0},
    "V out of range": lambda d: {**d, "V1": 1e6},
    "string in numeric field": lambda d: {**d, "V1": "NOT_A_NUMBER"},
    "unknown field": lambda d: {**d, "amount_usd": 10.0},
    "wrong type for Amount": lambda d: {**d, "Amount": [1, 2]},
}


@pytest.mark.parametrize("name", list(BAD))
def test_malformed_payloads_get_a_clean_422(client, good, name):
    r = client.post("/predict", json=BAD[name](good))
    assert r.status_code == 422
    b = r.json()
    assert b["error"] == "validation_error" and b["request_id"] and b["detail"]
    assert all({"field", "message"} <= set(d) for d in b["detail"])


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(client, good, token):
    text = json.dumps({**good, "Amount": 0}).replace('"Amount": 0', f'"Amount": {token}')
    r = client.post("/predict", content=text, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize("content", ["{not json", "", "[1, 2, 3]", "null"])
def test_garbage_bodies_get_422_not_500(client, content):
    r = client.post("/predict", content=content, headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "validation_error"
    assert all(d["field"] == "body" for d in r.json()["detail"])  # never a character offset like "1"


def test_error_responses_do_not_echo_input_values(client, good):
    r = client.post("/predict", json={**good, "V1": "SECRET_TOKEN_123"})
    assert r.status_code == 422 and "SECRET_TOKEN_123" not in r.text


def test_wrong_method_is_405(client):
    assert client.get("/predict").status_code == 405


# ----------------------------------------------------------------------------- API and batch agree on validity
CASES = {
    "valid": lambda d: d,
    "negative amount": lambda d: {**d, "Amount": -1.0},
    "amount above limit": lambda d: {**d, "Amount": AMOUNT_MAX * 2},
    "negative time": lambda d: {**d, "Time": -5.0},
    "V out of range": lambda d: {**d, "V7": 5_000.0},
    "5 missing V (allowed)": lambda d: {**d, **{f"V{i}": None for i in range(1, 6)}},
    "6 missing V (rejected)": lambda d: {**d, **{f"V{i}": None for i in range(1, 7)}},
    "Amount null": lambda d: {**d, "Amount": None},
}


@pytest.mark.parametrize("name", list(CASES))
def test_api_and_batch_validation_agree(client, good, name):
    p = CASES[name](good)
    api_accepts = client.post("/predict", json=p).status_code == 200
    _, reason = validate_frame(pd.DataFrame([p]))
    assert api_accepts == bool(reason.isna().iloc[0]), f"API and batch disagree on: {name}"


# ----------------------------------------------------------------------------- request ids
def test_request_id_generated_and_safe_client_id_echoed(client, good):
    assert client.get("/health").headers["X-Request-ID"]
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    evil = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"}).headers["X-Request-ID"]
    assert evil != "bad id\twith spaces" and " " not in evil
    assert float(client.post("/predict", json=good).headers["X-Process-Time-ms"]) > 0


# ----------------------------------------------------------------------------- failure behaviour
def boom(*_a, **_k):
    raise RuntimeError("internal detail: secret path C:/x")


def test_model_failure_degrades_to_the_fallback_rule_and_then_recovers(client, good, monkeypatch):
    monkeypatch.setattr(client.app.state.scorer, "predict_array", boom)
    r = client.post("/predict", json={**good, "transaction_id": "t1"})
    assert r.status_code == 200
    b = r.json()
    assert b["degraded"] is True and b["scoring_mode"] == "fallback_rule" and b["model_version"] == "fallback"
    assert b["decision_threshold"] is None and b["fallback_reason"] == "RuntimeError" and b["transaction_id"] == "t1"
    assert 0 <= b["fraud_probability"] <= 1
    assert "secret" not in r.text  # only the exception CLASS is exposed, never its message
    monkeypatch.undo()  # the model comes back -> the very next request is served normally
    ok = client.post("/predict", json=good).json()
    assert ok["degraded"] is False and ok["scoring_mode"] == "model" and ok["fallback_reason"] is None


def test_fallback_rule_fires_on_a_suspicious_value_and_stays_quiet_otherwise(client, good, monkeypatch):
    rule = client.app.state.scorer.fallback.rule
    monkeypatch.setattr(client.app.state.scorer, "predict_array", boom)
    hot = client.post("/predict", json={**good, rule["feature"]: rule["direction"] * (rule["score_threshold"] + 5)}).json()
    assert hot["is_fraud"] is True and hot["fraud_probability"] == pytest.approx(rule["p_hit"])
    cold = client.post("/predict", json={**good, rule["feature"]: rule["direction"] * (rule["score_threshold"] - 5)}).json()
    assert cold["is_fraud"] is False and cold["fraud_probability"] == pytest.approx(rule["p_miss"])


def test_fallback_uses_the_prior_when_the_rule_is_unavailable_or_its_feature_missing(client, good, monkeypatch):
    scorer = client.app.state.scorer
    monkeypatch.setattr(scorer, "predict_array", boom)
    missing_feature = {k: v for k, v in good.items() if k != scorer.fallback.rule["feature"]}
    if scorer.fallback.rule["feature"] != "Amount":  # Amount is mandatory; the V-features may be absent
        b = client.post("/predict", json=missing_feature).json()
        assert b["scoring_mode"] == "fallback_prior" and b["is_fraud"] is False
        assert b["fraud_probability"] == pytest.approx(scorer.train_fraud_rate)
    monkeypatch.setattr(scorer.fallback, "rule", None)
    b = client.post("/predict", json=good).json()
    assert b["scoring_mode"] == "fallback_prior" and b["degraded"] is True and b["is_fraud"] is False


def test_if_the_fallback_also_fails_the_client_gets_a_clean_500(client, good, monkeypatch):
    monkeypatch.setattr(client.app.state.scorer, "predict_array", boom)
    monkeypatch.setattr(client.app.state.scorer.fallback, "score", boom)
    r = client.post("/predict", json=good)
    assert r.status_code == 500 and r.json()["error"] == "internal_error"
    assert "secret" not in r.text and "Traceback" not in r.text
    assert client.get("/health").status_code == 200  # service stays up after the failure


def test_health_advertises_the_available_fallback(client):
    assert client.get("/health").json()["fallback"] == "rule"


def test_metrics_endpoint_reflects_traffic_and_ignores_probes(real_sample, monkeypatch):
    good = payload(real_sample.iloc[30])
    with TestClient(create_app()) as c:
        for _ in range(5):
            assert c.post("/predict", json=good).status_code == 200
        assert c.post("/predict", json={**good, "Amount": -1}).status_code == 422
        assert c.post("/predict", json={**good, "V3": None}).status_code == 200  # imputed
        monkeypatch.setattr(c.app.state.scorer, "predict_array", boom)
        assert c.post("/predict", json=good).json()["degraded"] is True  # served by the fallback
        c.get("/health")
        c.get("/metrics")  # probes and scrapes must not count as traffic
        m = c.get("/metrics").json()
    assert m["predict_requests_total"] == 8
    assert m["responses"] == {"2xx": 7, "4xx": 1, "5xx": 0}
    assert m["rates"]["imputed_features"] == pytest.approx(1 / 8)
    assert m["rates"]["degraded_fallback"] == pytest.approx(1 / 8)
    assert m["latency_ms_recent"]["window"] == 8 and m["latency_ms_recent"]["p99"] > 0


def test_missing_artifacts_start_in_unavailable_mode(tmp_path, good):
    with TestClient(create_app(tmp_path)) as c:  # empty directory: no model
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["status"] == "unavailable" and h.json()["model_loaded"] is False
        r = c.post("/predict", json=good)
        assert r.status_code == 503 and r.json()["error"] == "model_unavailable"


def test_corrupt_model_file_is_reported_not_crashed(tmp_path, good):
    for name in ("preprocessor.joblib", "threshold.json"):
        shutil.copy(ARTIFACTS_DIR / name, tmp_path / name)
    (tmp_path / "model.joblib").write_bytes(b"this is not a pickle")
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=good).status_code == 503


def test_artifact_feature_mismatch_is_detected(tmp_path):
    for name in ("preprocessor.joblib", "model.joblib"):
        shutil.copy(ARTIFACTS_DIR / name, tmp_path / name)
    meta = json.loads((ARTIFACTS_DIR / "threshold.json").read_text())
    meta["raw_features"] = meta["raw_features"][:-1]  # simulate artifacts from a different code version
    (tmp_path / "threshold.json").write_text(json.dumps(meta))
    from serving.predictor import ArtifactError

    with pytest.raises(ArtifactError, match="feature contract"):
        FraudScorer(tmp_path)


# ----------------------------------------------------------------------------- critical-feature policy
def _critical(client) -> str:
    crit = client.app.state.scorer.critical_features
    assert crit, "artifacts/critical_features.json should name a critical feature (run python -m src.fallback)"
    return crit[0]


def test_missing_critical_feature_is_answered_by_the_fallback_not_the_model(client, good):
    c = _critical(client)
    for body in ({**good, c: None}, {k: v for k, v in good.items() if k != c}):  # explicit null and absent
        r = client.post("/predict", json=body)
        assert r.status_code == 200
        b = r.json()
        assert b["degraded"] is True and b["model_version"] == "fallback" and b["decision_threshold"] is None
        assert b["scoring_mode"] in ("fallback_rule", "fallback_prior")
        assert b["fallback_reason"] == f"critical_feature_missing:{c}" and c in b["imputed_features"]


def test_missing_non_critical_feature_still_goes_to_the_model(client, good):
    non_critical = next(f for f in ("V12", "V4", "V14") if f not in client.app.state.scorer.critical_features)
    b = client.post("/predict", json={**good, non_critical: None}).json()
    assert b["degraded"] is False and b["scoring_mode"] == "model" and b["fallback_reason"] is None


def test_api_and_batch_scoring_agree_including_critical_missing_rows(client, real_sample):
    scorer = client.app.state.scorer
    rows = real_sample.iloc[::7].copy()
    rows.loc[rows.index[::2], _critical(client)] = np.nan  # every other row loses the critical feature
    p, flag, mode = scorer.score_safe(rows[RAW_FEATURES].to_numpy(dtype=float))
    assert {"model", "fallback_rule"} <= set(mode)  # the sample really exercises both routes
    for i, (_, r) in enumerate(rows.iterrows()):
        body = {c: (None if np.isnan(r[c]) else float(r[c])) for c in RAW_FEATURES}
        b = client.post("/predict", json=body).json()
        assert b["fraud_probability"] == pytest.approx(p[i], abs=1e-12)
        assert b["is_fraud"] == bool(flag[i]) and b["scoring_mode"] == mode[i]


def test_critical_routing_is_disabled_without_the_artifact_and_says_so(tmp_path, real_sample, caplog):
    for name in ("preprocessor.joblib", "model.joblib", "threshold.json"):
        shutil.copy(ARTIFACTS_DIR / name, tmp_path / name)
    with caplog.at_level("WARNING"):
        scorer = FraudScorer(tmp_path)
    assert scorer.critical_features == [] and "routing DISABLED" in caplog.text
    X = real_sample[RAW_FEATURES].iloc[:3].to_numpy(dtype=float)
    X[:, RAW_FEATURES.index("V10")] = np.nan
    assert set(scorer.score_safe(X)[2]) == {"model"}


@pytest.mark.parametrize("content", ["{ not json", '{"features": ["NOT_A_FEATURE"]}', '{"wrong": 1}'])
def test_bad_critical_file_disables_routing_instead_of_crashing(tmp_path, real_sample, content):
    for name in ("preprocessor.joblib", "model.joblib", "threshold.json"):
        shutil.copy(ARTIFACTS_DIR / name, tmp_path / name)
    (tmp_path / "critical_features.json").write_text(content)
    assert FraudScorer(tmp_path).critical_features == []


def test_metrics_count_critical_fallbacks_as_degraded(real_sample):
    good = payload(real_sample.iloc[30])
    with TestClient(create_app()) as c:
        crit = c.app.state.scorer.critical_features[0]
        c.post("/predict", json=good)
        c.post("/predict", json={**good, crit: None})
        m = c.get("/metrics").json()
    assert m["rates"]["degraded_fallback"] == pytest.approx(0.5)
