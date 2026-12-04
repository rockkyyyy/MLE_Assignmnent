"""Request/response contracts for the fraud-scoring API (Pydantic v2) and the shared input limits.

The limits below are used by BOTH the REST API (here, via Pydantic) and the batch CLI (via
`serving.predictor.validate_frame`), so a transaction is accepted or rejected identically on
either path. Bounds are ~10x wider than anything seen in training (max |V| 73, max Amount 19,657),
so they only reject values that cannot be real, while genuine outliers are still scored.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src.data_pipeline import V_COLS

# --------------------------------------------------------------------------- shared limits
TIME_MAX = 1e10  # seconds since the start of the observation window
AMOUNT_MAX = 1_000_000.0
V_ABS_MAX = 1_000.0
MAX_MISSING_V = 5  # more than this many absent/null V-features -> too little signal, reject


# --------------------------------------------------------------------------- request
class _TransactionBase(BaseModel):
    """Raw transaction as produced upstream. Unknown fields are rejected (catches typos such as
    `amount` instead of `Amount`, which would otherwise be silently ignored)."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(None, max_length=64, description="Echoed back for traceability.")
    Time: float = Field(..., ge=0, le=TIME_MAX, allow_inf_nan=False,
                        description="Seconds since the start of the observation window (only its hour-of-day is used).")
    Amount: float = Field(..., ge=0, le=AMOUNT_MAX, allow_inf_nan=False, description="Transaction amount (>= 0).")

    @model_validator(mode="after")
    def _not_too_many_missing(self):
        missing = [c for c in V_COLS if getattr(self, c) is None]
        if len(missing) > MAX_MISSING_V:
            raise ValueError(f"{len(missing)} of {len(V_COLS)} V-features are missing; at most {MAX_MISSING_V} allowed")
        return self


# V1..V28 are optional (null/absent -> imputed with the training median, and reported in the response).
TransactionRequest = create_model(
    "TransactionRequest",
    __base__=_TransactionBase,
    **{c: (float | None, Field(None, ge=-V_ABS_MAX, le=V_ABS_MAX, allow_inf_nan=False,
                               description="Anonymised PCA component; null/absent is imputed.")) for c in V_COLS},
)


# --------------------------------------------------------------------------- responses
class PredictionResponse(BaseModel):
    transaction_id: str | None
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool = Field(..., description="Model mode: fraud_probability >= decision_threshold. Fallback: the rule fired.")
    decision_threshold: float | None = Field(None, description="Model decision threshold; null in fallback modes.")
    model_version: str = Field(..., description="Model id, or 'fallback' when the model could not score.")
    imputed_features: list[str] = Field(default_factory=list, description="Features that were null/absent and imputed.")
    scoring_mode: str = Field("model", description="'model' | 'fallback_rule' | 'fallback_prior'")
    degraded: bool = Field(False, description="True when the answer came from a fallback, not the model.")
    fallback_reason: str | None = Field(
        None, description="Why the fallback answered: 'critical_feature_missing:<names>' or the exception CLASS "
                          "that broke scoring (never its message).")


class HealthResponse(BaseModel):
    status: str  # "ok" | "unavailable"
    model_loaded: bool
    model_version: str | None = None
    decision_threshold: float | None = None
    fallback: str | None = Field(None, description="Backup available if scoring fails: 'rule' or 'prior'.")
    uptime_seconds: float


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: str
    request_id: str | None = None
    detail: list[ErrorDetail] = Field(default_factory=list)
