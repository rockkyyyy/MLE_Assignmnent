"""Transport-independent scoring core, shared by the REST API and the batch CLI.

Keeping ONE implementation of "raw transaction -> fraud probability" guarantees the two serving
paths cannot disagree (no training/serving skew). Neither path contains any modelling logic.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from serving.schemas import AMOUNT_MAX, MAX_MISSING_V, TIME_MAX, V_ABS_MAX
from src.data_pipeline import ARTIFACTS_DIR, MODEL_FEATURES, RAW_FEATURES, V_COLS
from src.fallback import CRITICAL_FILE, FallbackScorer
from src.fast_inference import FastPreprocessor

log = logging.getLogger(__name__)


def _probe_matrix() -> np.ndarray:
    """Deterministic rows (random + NaN / inf / negative / huge values) for the start-up self-check."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 4, size=(64, len(RAW_FEATURES)))
    X[:, 0] = rng.uniform(0, 5e5, 64)
    X[:, -1] = rng.lognormal(3, 2.5, 64)
    X[0, 5], X[1, -1], X[2, 0] = np.nan, np.nan, np.nan
    X[3, -1], X[4, -1], X[5, 0], X[6, 2], X[7, -1] = -25.0, np.inf, np.inf, -np.inf, 1e12
    X[8, 1:-1] = np.nan
    return X


class ArtifactError(RuntimeError):
    """Model artifacts are missing, unreadable, or inconsistent with this code version."""


class SchemaError(ValueError):
    """Input is structurally unusable (e.g. required columns absent) - no row can be scored."""


class FraudScorer:
    """Loads the serialised preprocessor + model + threshold and scores raw transactions."""

    def __init__(self, artifacts_dir: Path | str = ARTIFACTS_DIR, n_jobs: int | None = 1):
        d = Path(artifacts_dir)
        try:
            self.preprocessor = joblib.load(d / "preprocessor.joblib")
            self.model = joblib.load(d / "model.joblib")
            self.meta = json.loads((d / "threshold.json").read_text())
        except FileNotFoundError as e:
            raise ArtifactError(f"missing artifact file: {e.filename}") from e
        except Exception as e:  # corrupt pickle, bad JSON, version mismatch, ...
            raise ArtifactError(f"could not load artifacts from {d}: {e}") from e

        # Fail fast if artifacts and code disagree on the feature contract.
        if self.meta.get("raw_features") != RAW_FEATURES or list(self.model.booster_.feature_name()) != MODEL_FEATURES:
            raise ArtifactError("artifact feature contract does not match src.data_pipeline (retrain the model)")

        # One thread per request is fastest for single rows (no thread start-up cost); batch uses all cores.
        self.model.set_params(n_jobs=n_jobs)
        self._predict_kwargs = {"num_threads": n_jobs} if n_jobs else {}
        self.threshold = float(self.meta["threshold"])
        self.train_fraud_rate = float(self.meta["train_fraud_rate"])
        digest = hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest()[:8]
        self.model_version = f"lightgbm-{digest}"
        self._fast = self._build_fast_path()
        self.fallback = FallbackScorer.load(d, self.train_fraud_rate)  # backup if the model cannot answer
        self.critical_features = self._load_critical_features(d)

    @staticmethod
    def _load_critical_features(d: Path) -> list[str]:
        """Features the model cannot do without (see src.fallback.find_critical_features). Never raises."""
        try:
            feats = list(json.loads((d / CRITICAL_FILE).read_text())["features"])
            unknown = [f for f in feats if f not in RAW_FEATURES]
            if unknown:
                raise ValueError(f"unknown feature names {unknown}")
            return feats
        except Exception as exc:
            log.warning("critical-feature routing DISABLED (%s: %s); run `python -m src.fallback`", type(exc).__name__, exc)
            return []

    def missing_critical_features(self, row: dict) -> list[str]:
        """Critical features that are absent/None/non-finite in a single raw-feature dict (API path)."""
        out = []
        for f in self.critical_features:
            v = row.get(f)
            if v is None or not np.isfinite(v):
                out.append(f)
        return out

    def _build_fast_path(self) -> FastPreprocessor | None:
        """NumPy preprocessing, enabled only if it reproduces the sklearn pipeline on the probe rows."""
        try:
            fast = FastPreprocessor.from_pipeline(self.preprocessor)
            probe = _probe_matrix()
            reference = self.preprocessor.transform(pd.DataFrame(probe, columns=RAW_FEATURES)).to_numpy()
            if not np.allclose(fast.transform(probe), reference, rtol=0, atol=1e-12):
                raise ValueError("fast path disagrees with the sklearn pipeline on the probe rows")
            return fast
        except Exception as exc:
            log.error("fast preprocessing DISABLED (%s); serving the slower sklearn path", exc)
            return None

    def predict_array(self, X: np.ndarray) -> np.ndarray:
        """Fraud probabilities for an (n, 30) float array in RAW_FEATURES order (NaN = missing). Hot path."""
        if self._fast is None:
            return self.predict_proba_reference(pd.DataFrame(X, columns=RAW_FEATURES))
        return self.model.booster_.predict(self._fast.transform(X), **self._predict_kwargs)

    def predict_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Fraud probability for each row of a frame holding the RAW_FEATURES columns."""
        return self.predict_array(X_raw[RAW_FEATURES].to_numpy(dtype="float64"))

    def predict_proba_reference(self, X_raw: pd.DataFrame) -> np.ndarray:
        """The original sklearn path: slower, but the source of truth the fast path is tested against."""
        return self.model.predict_proba(self.preprocessor.transform(X_raw[RAW_FEATURES]))[:, 1]

    def score_safe(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score an (n, 30) float array (RAW_FEATURES order, NaN = missing) with the full reliability policy.

        Rows missing a CRITICAL feature are answered by the fallback (the model would be guessing);
        every other row goes to the model. Returns (probability, is_fraud, scoring_mode) arrays in
        input order. This is the batch path's equivalent of what /predict does per request.
        """
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        proba, flag = np.empty(n), np.zeros(n, dtype=bool)
        mode = np.full(n, "model", dtype=object)
        if self.critical_features:
            idx = [RAW_FEATURES.index(f) for f in self.critical_features]
            use_fallback = ~np.isfinite(X[:, idx]).all(axis=1)
        else:
            use_fallback = np.zeros(n, dtype=bool)
        if (~use_fallback).any():
            p = self.predict_array(X[~use_fallback])
            proba[~use_fallback], flag[~use_fallback] = p, p >= self.threshold
        if use_fallback.any():
            proba[use_fallback], flag[use_fallback], mode[use_fallback] = self.fallback.score_matrix(X[use_fallback], RAW_FEATURES)
        return proba, flag, mode


def validate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Vectorised row-level validation for batch input (mirrors the API's Pydantic limits).

    Returns (numeric frame with the RAW_FEATURES columns, reason Series). `reason` is NaN for a
    valid row, otherwise the FIRST problem found. Null/empty V-features are allowed (they are
    imputed downstream) up to MAX_MISSING_V per row; Time and Amount are mandatory.

    Raises SchemaError if a required column is absent entirely (nothing can be scored then).
    """
    absent = [c for c in RAW_FEATURES if c not in df.columns]
    if absent:
        raise SchemaError(f"input is missing required columns: {absent}")

    reason = pd.Series(np.nan, index=df.index, dtype="object")

    def flag(mask: pd.Series, text: str) -> None:
        reason.loc[mask & reason.isna()] = text  # first failure wins

    num = pd.DataFrame(index=df.index)
    for c in RAW_FEATURES:
        raw = df[c]
        coerced = pd.to_numeric(raw, errors="coerce").astype("float64")
        flag(coerced.isna() & raw.notna(), f"non-numeric value in {c}")
        flag(np.isinf(coerced), f"non-finite value in {c}")
        num[c] = coerced

    flag(num["Time"].isna(), "missing Time")
    flag(num["Amount"].isna(), "missing Amount")
    flag((num["Time"] < 0) | (num["Time"] > TIME_MAX), "Time out of range")
    flag((num["Amount"] < 0) | (num["Amount"] > AMOUNT_MAX), "Amount out of range")
    flag((num[V_COLS].abs() > V_ABS_MAX).any(axis=1), "V-feature out of range")
    flag(num[V_COLS].isna().sum(axis=1) > MAX_MISSING_V, f"more than {MAX_MISSING_V} V-features missing")
    return num, reason
