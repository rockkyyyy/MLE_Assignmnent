"""ServiceMetrics: the counters the monitoring plan alerts on."""
import threading

import pytest

from serving.metrics import ServiceMetrics


def test_empty_snapshot_is_well_formed():
    s = ServiceMetrics().snapshot()
    assert s["predict_requests_total"] == 0 and s["latency_ms_recent"] == {"window": 0}
    assert s["rates"]["error_5xx"] == 0


def test_counts_and_rates():
    m = ServiceMetrics()
    for status in (200, 200, 200, 422, 500):
        m.record(status, 10.0)
    m.record(200, 10.0, degraded=True, imputed=True)
    s = m.snapshot()
    assert s["predict_requests_total"] == 6
    assert s["responses"] == {"2xx": 4, "4xx": 1, "5xx": 1}
    assert s["rates"]["error_5xx"] == pytest.approx(1 / 6)
    assert s["rates"]["rejected_4xx"] == pytest.approx(1 / 6)
    assert s["rates"]["degraded_fallback"] == pytest.approx(1 / 6)
    assert s["rates"]["imputed_features"] == pytest.approx(1 / 6)


def test_percentiles_over_the_sliding_window():
    m = ServiceMetrics(window=100)
    for i in range(1, 101):
        m.record(200, float(i))
    lat = m.snapshot()["latency_ms_recent"]
    assert lat["window"] == 100 and lat["p50"] == pytest.approx(50.5) and lat["p99"] == pytest.approx(99.01)


def test_window_forgets_old_samples():
    m = ServiceMetrics(window=10)
    for _ in range(10):
        m.record(200, 1000.0)
    for _ in range(10):
        m.record(200, 5.0)
    lat = m.snapshot()["latency_ms_recent"]
    assert lat["window"] == 10 and lat["p99"] == pytest.approx(5.0)  # the slow past has aged out


def test_thread_safety_no_lost_updates():
    m = ServiceMetrics()

    def work():
        for _ in range(500):
            m.record(200, 1.0)

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert m.snapshot()["predict_requests_total"] == 4000
