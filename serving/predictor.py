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

log = logging.getLogger(__name__)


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
        self.threshold = float(self.meta["threshold"])
        self.train_fraud_rate = float(self.meta["train_fraud_rate"])
        digest = hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest()[:8]
        self.model_version = f"lightgbm-{digest}"

    def predict_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Fraud probability for each row of a frame holding the RAW_FEATURES columns."""
        return self.model.predict_proba(self.preprocessor.transform(X_raw[RAW_FEATURES]))[:, 1]

    def score(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_proba(X_raw)
        return pd.DataFrame({"fraud_probability": p, "is_fraud": p >= self.threshold}, index=X_raw.index)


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
