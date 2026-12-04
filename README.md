# Mini Production ML System: Card Fraud Detection

An end-to-end fraud-scoring system built for the *ML Model Engineering* graded assignment (Option B):
leak-free temporal splitting, a class-weighted LightGBM with a logistic-regression baseline, a FastAPI
service and a batch CLI that share one scoring core, profiling-driven optimisation, robustness testing,
drift monitoring and a degraded-mode fallback.

**Data:** the public credit-card fraud dataset (ULB / Worldline, on Kaggle): 284,807 transactions over 48 h,
492 frauds (0.17%). It is fetched by script and never committed (150 MB).

## Results at a glance

| | |
|---|---|
| Test PR-AUC, LightGBM vs logistic regression | **0.748** vs **0.749** (paired bootstrap: no significant difference) |
| Operating point (threshold chosen on validation) | precision 0.736, recall 0.707, 12.6 alerts per 10k transactions |
| API latency over real HTTP, p50 / p95 / p99 | 50 / 71 / 93 ms **before** profiling-driven fix, **9 / 12 / 15 ms after** |
| Robustness | losing feature `V10` alone drops PR-AUC 0.80 to 0.15, so such requests are routed to a fallback |
| Tests | 175 automated tests (`python -m pytest`) |

The full write-up (design, tables, figures) is the PDF report; this README is the quickstart.
Numbers above are a snapshot; the source of truth is `reports/*.json`.

## Repository layout

```
src/
  fetch_data.py       download the dataset (idempotent)
  data_pipeline.py    ingest, strict temporal split, leak-free preprocessing pipeline
  train.py            baselines, class-weighted LightGBM, threshold, all artifacts
  evaluate.py         PR-AUC, operating-point metrics, bootstrap CIs, figures
  fast_inference.py   NumPy preprocessing, equal to the sklearn pipeline (tested)
  fallback.py         degraded-mode rule + critical-feature detection
  monitor.py          PSI / KS drift monitor (build / check / demo)
  robustness.py       missing-value, outlier and malformed-input evaluation
serving/
  app.py              FastAPI service: /health  /predict  /metrics
  schemas.py          Pydantic request/response contracts and input limits
  predictor.py        the shared scoring core used by BOTH serving paths
  predict_batch.py    batch CLI
  benchmark.py        latency / throughput profiling
  metrics.py          in-process service metrics
tests/                pytest suite
artifacts/            serialised pipeline, model, threshold, fallback, reference stats
reports/              metrics, benchmarks, drift and robustness results, figures
examples/             sample request payloads and a sample batch file
report/               builds the PDF report from the files above
```

## Quickstart

Python 3.12. Commands run from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt   # pinned versions
python src/fetch_data.py          # downloads data/raw/creditcard.csv
python -m src.train               # 2-5 min: trains, evaluates once on test, writes artifacts/ and reports/
```

> Always run modules with `python -m ...` from the repo root. Running a file directly makes pickled classes
> reference `__main__`, which the API cannot load.

### Online path (REST)

```bash
uvicorn serving.app:app --port 8000        # interactive docs at http://127.0.0.1:8000/docs

curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/fraud_transaction.json
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/legit_transaction.json
curl http://127.0.0.1:8000/metrics
```

(In Windows PowerShell use `curl.exe`.) A scored response:

```json
{"transaction_id":"fraud-demo","fraud_probability":0.99998,"is_fraud":true,"decision_threshold":0.699,
 "model_version":"lightgbm-cbc176b4","imputed_features":[],"scoring_mode":"model","degraded":false}
```

* **Malformed payloads** (missing field, negative amount, text, NaN, unknown field, bad JSON) get HTTP 422 naming
  the field. The offending value is never echoed back.
* **Missing V-features** (null or absent, up to 5) are imputed with training medians and listed in `imputed_features`.
* **Missing critical feature** (`V10`): edit `examples/fraud_transaction.json` and set `"V10": null`. The answer then comes
  from the fallback rule with `"degraded": true` and `"fallback_reason": "critical_feature_missing:V10"`.
* If the model files are missing or corrupt at start-up, `/health` returns 503 and `/predict` answers 503.

### Batch path (CLI)

```bash
python -m serving.predict_batch --input examples/sample_batch.csv --output out/scored.csv --id-column tx_id
```

Writes `out/scored.csv` (`record_id, fraud_probability, is_fraud, n_imputed, scoring_mode`),
`out/scored_rejects.csv` (rows that could not be scored, with the reason) and `out/scored.summary.json`
(counts, threshold, throughput). The sample file deliberately contains two bad rows (rejected), one row missing `V10`
(answered by the fallback) and one row missing `V5` (imputed). Exit codes: 0 success, 1 fatal error, 3 reject rate too high.

### Tests, profiling, monitoring, robustness

```bash
python -m pytest                                                      # all tests (see note below)
python -m serving.benchmark run --label after --out reports/benchmark_after.json
python -m serving.benchmark compare --before reports/benchmark_before.json --after reports/benchmark_after.json
python -m src.monitor check --input examples/sample_batch.csv         # drift status: exit 0 ok / 10 warn / 20 alert
python -m src.monitor demo                                            # detection experiments -> reports/drift_report.json
python -m src.robustness                                              # -> reports/robustness.json
```

The suite has 175 tests. The 4 in `tests/test_report.py` are skipped until you have built the report figures
(`python -m report.make_figures`), so a fresh clone shows `171 passed, 4 skipped`. A from-scratch clone, install, train and
test run reproduced every metric, the threshold and the critical-feature list exactly.

## Design notes

* **No leakage.** The split is chronological (60 / 20 / 20) using timestamp cut-offs. One scikit-learn pipeline holds every
  preprocessing step and is fitted on the training partition only; tests prove it.
* **Imbalance** is handled with a class-weighted loss and threshold tuning (no oversampling). Headline metric is PR-AUC with
  bootstrap 95% intervals, because the test split holds only 75 frauds.
* **One scoring core.** The API and the batch CLI both call `serving/predictor.py`, so they cannot disagree. A test sends the
  same rows through both and checks identical results.
* **Profiling-driven speed-up.** Measurement showed sklearn preprocessing was about 90% of single-request latency. A NumPy
  re-implementation (constants read from the fitted pipeline) is checked equal to sklearn to 1e-12 and re-verified at start-up.
* **Reliability ladder:** model, then single-feature rule, then training prior, then a clean 503. Fail fast at start-up,
  degrade at run time; the batch path is fail-closed.
* **Monitoring tiers.** Input drift alone is a WARN and a retrain *candidate*; a change in the model's own behaviour (score PSI,
  alert rate) or a stuck / mostly-missing top feature is an ALERT. See `src/monitor.py` for every threshold.

## Artifacts (`artifacts/`)

| File | Purpose |
|---|---|
| `preprocessor.joblib` | fitted preprocessing pipeline |
| `model.joblib` | LightGBM classifier |
| `threshold.json` | operating threshold and metadata (contains no test-set numbers) |
| `fallback.json` | degraded-mode rule |
| `critical_features.json` | inputs the model cannot lose (found by blanking each feature on validation data) |
| `reference_stats.json` | drift-monitor reference (aggregates only, no raw transactions) |

## Reproducibility and caveats

* Training is deterministic: a clean retrain reproduced every metric and the threshold exactly.
* The dataset's 48-hour history contains a genuine step change at the 24 h mark; this is why feature drift alone is not an alert.
* Latency numbers were measured on one Windows machine with a single uvicorn worker and vary by about 10-15% run to run.
* Docker is not provided (optional per the brief); the pinned `requirements.txt` gives a clean local run.

## Building the PDF report

The report is generated from the files in this repo, so its numbers cannot drift from the code. It needs Microsoft Edge or Chrome.

```bash
python -m report.make_figures
python -m report.build_report --student-id <ID> --name "<Full Name>"
```
