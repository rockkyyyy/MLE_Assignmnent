"""NumPy fast path for the fitted preprocessing pipeline (a profiling-driven optimisation).

Why this exists
---------------
Benchmarking showed the sklearn preprocessing pipeline costs ~35 ms per single-row request, about
90% of end-to-end latency (the LightGBM model itself takes ~3 ms). sklearn is built for batches:
per-call input validation, pandas wrapping and ColumnTransformer dispatch dominate for one row.

How it stays correct
--------------------
`FastPreprocessor` re-implements the SAME arithmetic with plain NumPy and reads every constant
(imputer medians, scaler means / scales) out of the fitted sklearn pipeline, so there is no second
artifact that could drift. Equality with sklearn is enforced two ways:
  * tests/test_fast_inference.py compares both paths on real rows and nasty edge cases;
  * `serving.predictor.FraudScorer` re-checks them at start-up and silently falls back to the
    sklearn path (with an error log) if they ever disagree.
"""
from __future__ import annotations

import numpy as np

from src.data_pipeline import MODEL_FEATURES, RAW_FEATURES, V_COLS

_N_V = len(V_COLS)
_AMOUNT_COL = RAW_FEATURES.index("Amount")  # raw layout: [Time, V1..V28, Amount]


class FastPreprocessor:
    """raw (n, 30) float array in RAW_FEATURES order -> model-ready (n, 31) array in MODEL_FEATURES order."""

    n_in = len(RAW_FEATURES)
    n_out = len(MODEL_FEATURES)

    def __init__(self, v_median, v_mean, v_scale, amt_median, amt_center, amt_scale, hour_median):
        self.v_median = np.asarray(v_median, dtype=np.float64)
        self.v_mean = np.asarray(v_mean, dtype=np.float64)
        self.v_scale = np.asarray(v_scale, dtype=np.float64)
        self.amt_median, self.amt_center, self.amt_scale = float(amt_median), float(amt_center), float(amt_scale)
        self.hour_median = np.asarray(hour_median, dtype=np.float64)

    @classmethod
    def from_pipeline(cls, pre) -> "FastPreprocessor":
        """Read the learned constants out of the fitted `build_preprocessor()` pipeline."""
        cols = pre.named_steps["columns"]
        fitted = {name: tr for name, tr, _ in cols.transformers_}
        layout = {name: list(c) for name, _, c in cols.transformers_}
        if (layout.get("v"), layout.get("amount"), layout.get("hour")) != (V_COLS, ["log_amount"], ["hour_sin", "hour_cos"]):
            raise ValueError("unsupported preprocessing pipeline layout for the fast path")
        v, a = fitted["v"].named_steps, fitted["amount"].named_steps
        return cls(v["impute"].statistics_, v["scale"].mean_, v["scale"].scale_,
                   a["impute"].statistics_[0], a["scale"].center_[0], a["scale"].scale_[0], fitted["hour"].statistics_)

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_in:
            raise ValueError(f"expected an array of shape (n, {self.n_in}) in RAW_FEATURES order, got {X.shape}")
        out = np.empty((X.shape[0], self.n_out), dtype=np.float64)

        # V1..V28: NaN and +/-inf -> train median, then standardise (same ops/order as StandardScaler)
        v = X[:, 1:1 + _N_V]
        out[:, :_N_V] = (np.where(np.isfinite(v), v, self.v_median) - self.v_mean) / self.v_scale

        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):  # inf // x is NaN by design
            log_amount = np.log1p(np.clip(X[:, _AMOUNT_COL], 0.0, None))  # negatives clipped, like FeatureBuilder
            hour = (X[:, 0] // 3600.0) % 24.0
            angle = 2 * np.pi * hour / 24
            hour_sin, hour_cos = np.sin(angle), np.cos(angle)

        log_amount = np.where(np.isfinite(log_amount), log_amount, self.amt_median)
        out[:, _N_V] = (log_amount - self.amt_center) / self.amt_scale  # RobustScaler
        out[:, _N_V + 1] = np.where(np.isfinite(hour_sin), hour_sin, self.hour_median[0])
        out[:, _N_V + 2] = np.where(np.isfinite(hour_cos), hour_cos, self.hour_median[1])
        return out
