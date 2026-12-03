"""Lightweight in-process service metrics, exposed as JSON at GET /metrics.

These are the signals the monitoring plan alerts on: latency percentiles over a sliding window,
5xx / 4xx rates, fallback ("degraded") rate, and how often requests needed imputation. In a real
deployment the same counters would be exported to Prometheus/CloudWatch; the JSON keeps this
project dependency-free while staying testable.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


class ServiceMetrics:
    """Thread-safe counters + a sliding window of the most recent /predict latencies."""

    def __init__(self, window: int = 2000):
        self._lock = threading.Lock()
        self._latency_ms: deque[float] = deque(maxlen=window)
        self._started = time.monotonic()
        self.window = window
        self.total = self.status_2xx = self.status_4xx = self.status_5xx = 0
        self.degraded = self.imputed = 0

    def record(self, status: int, latency_ms: float, degraded: bool = False, imputed: bool = False) -> None:
        with self._lock:
            self.total += 1
            if status < 300:
                self.status_2xx += 1
            elif status < 500:
                self.status_4xx += 1
            else:
                self.status_5xx += 1
            self.degraded += int(degraded)
            self.imputed += int(imputed)
            self._latency_ms.append(latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.asarray(self._latency_ms, dtype=float)
            n = max(self.total, 1)
            pctl = {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)} if lat.size else {}
            return {
                "uptime_seconds": round(time.monotonic() - self._started, 1),
                "predict_requests_total": self.total,
                "responses": {"2xx": self.status_2xx, "4xx": self.status_4xx, "5xx": self.status_5xx},
                "rates": {  # share of /predict requests
                    "error_5xx": self.status_5xx / n,
                    "rejected_4xx": self.status_4xx / n,
                    "degraded_fallback": self.degraded / n,
                    "imputed_features": self.imputed / n,
                },
                "latency_ms_recent": {"window": int(lat.size), **pctl},
            }
