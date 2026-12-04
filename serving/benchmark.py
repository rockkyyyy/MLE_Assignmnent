"""Empirical performance profiling: API latency percentiles, concurrency, batch throughput.

    python -m serving.benchmark run --label before --out reports/benchmark_before.json
    python -m serving.benchmark compare --before reports/benchmark_before.json \
                                        --after reports/benchmark_after.json

What is measured
  1. Component timing (in-process, 1 row): preprocessing vs model vs the path actually served.
  2. API latency over REAL HTTP (a uvicorn subprocess, keep-alive connections, pre-encoded
     payloads of real held-out transactions): p50 / p95 / p99 sequentially and at several
     concurrency levels, plus requests/second. Client-side time includes HTTP overhead;
     `server_*` is the service's own X-Process-Time-ms header.
  3. Batch throughput (rows/second) for the CLI end-to-end (CSV read + score + CSV write) and for
     scoring alone, at several input sizes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from serving.predict_batch import run_batch
from serving.predictor import FraudScorer
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, REPORTS_DIR, ROOT, load_raw, temporal_split

log = logging.getLogger("benchmark")
SEED = 42


# ----------------------------------------------------------------------------- helpers
def pct(samples_ms: list[float]) -> dict:
    a = np.asarray(samples_ms, dtype=float)
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def timeit_ms(fn, n: int = 300, warmup: int = 20) -> dict:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return pct(out)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def environment() -> dict:
    import lightgbm, sklearn  # noqa: E401

    return {"python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__}


def real_rows(n: int) -> pd.DataFrame:
    test = temporal_split(load_raw()).test
    return test[RAW_FEATURES].sample(n, random_state=SEED).reset_index(drop=True)


# ----------------------------------------------------------------------------- 1. components
def bench_components(scorer: FraudScorer) -> dict:
    one = real_rows(1).astype(float)
    ten_k = real_rows(10_000)
    served = scorer.predict_proba
    reference = getattr(scorer, "predict_proba_reference", scorer.predict_proba)
    res = {
        "single_row_served_path": timeit_ms(lambda: served(one)),
        "single_row_sklearn_reference": timeit_ms(lambda: reference(one)),
    }
    t = time.perf_counter()
    served(ten_k)
    res["10k_rows_served_path_seconds"] = round(time.perf_counter() - t, 4)
    t = time.perf_counter()
    reference(ten_k)
    res["10k_rows_sklearn_reference_seconds"] = round(time.perf_counter() - t, 4)
    return res


# ----------------------------------------------------------------------------- 2. API
class Server:
    """A real uvicorn process, so the numbers include the HTTP stack and JSON handling."""

    def __enter__(self):
        self.port = free_port()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(self.port), "--log-level", "warning"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.url = f"http://127.0.0.1:{self.port}"  # 127.0.0.1, not 'localhost' (avoids slow IPv6 fallback on Windows)
        for _ in range(120):
            try:
                if httpx.get(f"{self.url}/health", timeout=1).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.proc.terminate()
        raise RuntimeError("server did not become healthy in 60s")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _post_loop(url: str, bodies: list[bytes], n: int, offset: int) -> tuple[list[float], list[float], int]:
    client_ms, server_ms, errors = [], [], 0
    with httpx.Client(base_url=url, timeout=30, headers={"Content-Type": "application/json"}) as c:
        for i in range(n):
            t = time.perf_counter()
            r = c.post("/predict", content=bodies[(offset + i) % len(bodies)])
            client_ms.append((time.perf_counter() - t) * 1000)
            if r.status_code == 200:
                server_ms.append(float(r.headers["X-Process-Time-ms"]))
            else:
                errors += 1
    return client_ms, server_ms, errors


def bench_api(n_seq: int, n_warmup: int, levels: list[int], n_conc: int) -> dict:
    rows = real_rows(500)
    bodies = [json.dumps({k: float(v) for k, v in r.items()}).encode() for r in rows.to_dict("records")]
    out: dict = {}
    with Server() as srv:
        _post_loop(srv.url, bodies, n_warmup, 0)  # warm-up (imports, JIT-ish caches, connection pool)
        cl, sv, err = _post_loop(srv.url, bodies, n_seq, 1000)
        out["sequential"] = {"client": pct(cl), "server": pct(sv), "errors": err}
        log.info("sequential n=%d  client p50/p95/p99 = %.1f/%.1f/%.1f ms  server p50 = %.1f ms", n_seq,
                 *(out["sequential"]["client"][k] for k in ("p50_ms", "p95_ms", "p99_ms")), out["sequential"]["server"]["p50_ms"])
        out["concurrent"] = {}
        for c in levels:
            per = max(1, n_conc // c)
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                parts = list(ex.map(lambda k: _post_loop(srv.url, bodies, per, k * 97), range(c)))
            wall = time.perf_counter() - t0
            cl = [x for p in parts for x in p[0]]
            sv = [x for p in parts for x in p[1]]
            errs = sum(p[2] for p in parts)
            out["concurrent"][str(c)] = {"client": pct(cl), "server": pct(sv), "errors": errs,
                                         "requests_per_sec": round(len(cl) / wall, 1)}
            log.info("concurrency=%-2d client p50/p95/p99 = %.1f/%.1f/%.1f ms  %.0f req/s  errors=%d", c,
                     *(out["concurrent"][str(c)]["client"][k] for k in ("p50_ms", "p95_ms", "p99_ms")),
                     out["concurrent"][str(c)]["requests_per_sec"], errs)
    return out


# ----------------------------------------------------------------------------- 3. batch
def bench_batch(scorer: FraudScorer, sizes: list[int], repeats: int = 3) -> dict:
    base = real_rows(20_000)
    out: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in sizes:
            df = base.iloc[np.resize(np.arange(len(base)), n)].reset_index(drop=True)
            src = Path(tmp) / f"in_{n}.csv"
            df.to_csv(src, index=False)
            e2e, score_only = [], []
            for r in range(repeats):
                t = time.perf_counter()
                run_batch(src, Path(tmp) / f"out_{n}_{r}.csv", ARTIFACTS_DIR)
                e2e.append(time.perf_counter() - t)
                t = time.perf_counter()
                scorer.predict_proba(df)
                score_only.append(time.perf_counter() - t)
            out[str(n)] = {"end_to_end_rows_per_sec": round(n / statistics.median(e2e)),
                           "scoring_only_rows_per_sec": round(n / statistics.median(score_only)),
                           "end_to_end_seconds_median": round(statistics.median(e2e), 3)}
            log.info("batch n=%-7d end-to-end %7d rows/s | scoring only %8d rows/s", n,
                     out[str(n)]["end_to_end_rows_per_sec"], out[str(n)]["scoring_only_rows_per_sec"])
    return out


# ----------------------------------------------------------------------------- commands
def cmd_run(a) -> None:
    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=1)
    res = {"label": a.label, "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "environment": environment(), "components": bench_components(scorer)}
    log.info("components: %s", json.dumps(res["components"]))
    if not a.skip_api:
        res["api"] = bench_api(a.sequential, a.warmup, [int(x) for x in a.concurrency.split(",")], a.concurrent_requests)
    if not a.skip_batch:
        res["batch"] = bench_batch(FraudScorer(ARTIFACTS_DIR, n_jobs=None), [int(x) for x in a.batch_sizes.split(",")])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    log.info("wrote %s", a.out)


def cmd_compare(a) -> None:
    from src.evaluate import BLUE, INK, INK2, ORANGE, _axes, _fs, _save

    b, f = (json.loads(Path(p).read_text()) for p in (a.before, a.after))
    keys = ("p50_ms", "p95_ms", "p99_ms")
    bs, fs = b["api"]["sequential"]["client"], f["api"]["sequential"]["client"]
    print(f"{'single-request latency (client-side, sequential)':<52} {'before':>9} {'after':>9} {'speed-up':>9}")
    for k in keys:
        print(f"  {k[:3]:<50} {bs[k]:>8.2f}ms {fs[k]:>8.2f}ms {bs[k] / fs[k]:>8.1f}x")
    fig, ax = _axes(figsize=(6.4, 4.2))
    x, w = np.arange(len(keys)), 0.32  # bars stay slim; the gap between series is white space
    lift = 0.012 * max(bs[k] for k in keys)  # value label sits just above the bar cap
    for i, (name, src, color) in enumerate((("Before optimisation", bs, BLUE), ("After optimisation", fs, ORANGE))):
        vals = [src[k] for k in keys]
        ax.bar(x + (i - 0.5) * (w + 0.04), vals, width=w, color=color, label=name)
        for xi, v in zip(x + (i - 0.5) * (w + 0.04), vals):
            ax.text(xi, v + lift, f"{v:.1f}", ha="center", color=INK2, fontsize=_fs(8.5))
    ax.set_xticks(x, ["p50", "p95", "p99"])
    ax.set_ylabel("Request latency, ms (lower is better)")
    ax.legend(frameon=False, fontsize=_fs(8.5), labelcolor=INK2)
    ax.set_title("POST /predict latency over real HTTP", loc="left", fontsize=_fs(11), color=INK)
    _save(fig, Path(a.fig))
    print("figure:", a.fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--out", default=str(REPORTS_DIR / "benchmark.json"))
    r.add_argument("--sequential", type=int, default=1500, help="sequential requests measured")
    r.add_argument("--warmup", type=int, default=200)
    r.add_argument("--concurrency", default="1,4,16")
    r.add_argument("--concurrent-requests", type=int, default=1200, help="total requests per concurrency level")
    r.add_argument("--batch-sizes", default="1000,10000,56962,200000")
    r.add_argument("--skip-api", action="store_true")
    r.add_argument("--skip-batch", action="store_true")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--fig", default=str(REPORTS_DIR / "figures" / "latency_before_after.png"))
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
