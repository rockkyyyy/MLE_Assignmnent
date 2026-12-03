"""Online path: FastAPI service exposing GET /health and POST /predict.

Run from the repo root:   uvicorn serving.app:app --port 8000
Docs (auto-generated):    http://127.0.0.1:8000/docs

Design notes
* The model is loaded once at start-up (lifespan), never per request.
* If artifacts are missing/corrupt the process still starts: /health reports 503 "unavailable" so
  an orchestrator can see it, and /predict answers 503 with a clear JSON error (no stack traces).
* Every request gets an id (X-Request-ID) and one structured log line with its latency.
* NOTE: no `from __future__ import annotations` here - FastAPI resolves endpoint annotations itself.
"""
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.predictor import ArtifactError, FraudScorer
from serving.schemas import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    TransactionRequest,
)
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, V_COLS

log = logging.getLogger("fraud_api")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _setup_logging() -> None:
    root = logging.getLogger()
    if not root.handlers and not log.handlers:  # e.g. under uvicorn the app logger would otherwise be silent
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def _error(status: int, error: str, request: Request, detail: list[ErrorDetail] | None = None) -> JSONResponse:
    body = ErrorResponse(error=error, request_id=getattr(request.state, "request_id", None), detail=detail or [])
    return JSONResponse(status_code=status, content=body.model_dump())


def create_app(artifacts_dir: Path | str | None = None) -> FastAPI:
    artifacts_dir = Path(artifacts_dir or os.environ.get("FRAUD_ARTIFACTS_DIR", ARTIFACTS_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _setup_logging()
        app.state.started = time.monotonic()
        try:
            app.state.scorer = FraudScorer(artifacts_dir, n_jobs=1)
            log.info("model loaded: version=%s threshold=%.4f", app.state.scorer.model_version, app.state.scorer.threshold)
        except ArtifactError as exc:
            app.state.scorer = None
            log.error("model NOT loaded - serving 503 until fixed: %s", exc)
        yield

    app = FastAPI(title="Fraud scoring API", version="1.0.0", lifespan=lifespan,
                  description="Scores a card transaction with the trained LightGBM model.")

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        supplied = request.headers.get("X-Request-ID", "")
        request.state.request_id = supplied if _SAFE_ID.match(supplied) else uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # last line of defence: never leak a traceback to the client
            log.exception("request_id=%s unhandled error on %s %s", request.state.request_id, request.method, request.url.path)
            response = _error(500, "internal_error", request)
        latency_ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Process-Time-ms"] = f"{latency_ms:.2f}"
        log.info("request_id=%s method=%s path=%s status=%d latency_ms=%.2f", request.state.request_id, request.method,
                 request.url.path, response.status_code, latency_ms)
        return response

    # ------------------------------------------------------------------ errors
    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        """Compact 422: field + message only. The offending VALUE is never echoed back."""
        detail = [ErrorDetail(
                      field="body" if e["type"] == "json_invalid" else (".".join(str(p) for p in e["loc"] if p != "body") or "body"),
                      message=e["msg"])
                  for e in exc.errors()]
        return _error(422, "validation_error", request, detail)

    # ------------------------------------------------------------------ endpoints
    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health(request: Request):
        scorer = request.app.state.scorer
        body = HealthResponse(
            status="ok" if scorer else "unavailable",
            model_loaded=scorer is not None,
            model_version=scorer.model_version if scorer else None,
            decision_threshold=scorer.threshold if scorer else None,
            uptime_seconds=round(time.monotonic() - request.app.state.started, 1),
        )
        return body if scorer else JSONResponse(status_code=503, content=body.model_dump())

    @app.post("/predict", response_model=PredictionResponse,
              responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def predict(tx: TransactionRequest, request: Request):
        scorer = request.app.state.scorer
        if scorer is None:
            return _error(503, "model_unavailable", request)
        fields = tx.model_dump(exclude={"transaction_id"})
        imputed = [c for c in V_COLS if fields[c] is None]
        row = {k: (np.nan if v is None else v) for k, v in fields.items()}
        proba = float(scorer.predict_proba(pd.DataFrame([row], columns=RAW_FEATURES))[0])
        return PredictionResponse(
            transaction_id=tx.transaction_id,
            fraud_probability=proba,
            is_fraud=proba >= scorer.threshold,
            decision_threshold=scorer.threshold,
            model_version=scorer.model_version,
            imputed_features=imputed,
        )

    return app


app = create_app()
