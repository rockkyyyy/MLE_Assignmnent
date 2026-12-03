"""Degraded-mode scoring for when the primary model cannot answer.

Reliability ladder (each rung is simpler and less likely to fail than the one above):
    1. LightGBM model                           scoring_mode = "model"
    2. single-feature threshold rule (this file) scoring_mode = "fallback_rule"
    3. training-set fraud prior                  scoring_mode = "fallback_prior"
    4. clear 503 JSON error                      (nothing safe left to say)

The rule is deliberately tiny, interpretable, fitted on TRAIN data only, and needs nothing but the
raw request values - no sklearn, no LightGBM - so it can still answer when that stack is what broke.
Its "probabilities" are honest two-bucket frequencies measured on the training data.

CLI (fits on train, evaluates on VALIDATION, writes artifacts/fallback.json):  python -m src.fallback
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data_pipeline import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    V_COLS,
    load_raw,
    split_xy,
    temporal_split,
)

log = logging.getLogger(__name__)
FALLBACK_FILE = "fallback.json"
MIN_RULE_PRECISION = 0.5  # the backup may be less precise than the model, but should still be right half the time


def fit_fallback(X_train: pd.DataFrame, y_train, min_precision: float = MIN_RULE_PRECISION) -> dict:
    """Pick the single raw feature (and direction) with the best train PR-AUC, then a threshold.

    Threshold policy: lowest threshold (max recall) whose TRAIN precision is still >= min_precision.
    """
    y = np.asarray(y_train)
    best = None
    for feature in [*V_COLS, "Amount"]:
        x = X_train[feature].to_numpy(dtype=float)
        for direction in (+1, -1):  # +1: high values look fraudulent, -1: low values do
            ap = average_precision_score(y, direction * x)
            if best is None or ap > best[0]:
                best = (ap, feature, direction)
    _, feature, direction = best

    s = direction * X_train[feature].to_numpy(dtype=float)
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    ok = np.flatnonzero(p >= min_precision)
    i = int(ok[np.argmax(r[ok])]) if ok.size else int(np.argmax(2 * p * r / np.maximum(p + r, 1e-12)))
    hit = s >= t[i]
    value_thr = float(direction * t[i])
    return {
        "feature": feature,
        "direction": direction,
        "score_threshold": float(t[i]),  # rule fires when direction * value >= score_threshold
        "rule": f"{feature} {'>=' if direction == 1 else '<='} {value_thr:.4f}",
        "p_hit": float(y[hit].mean()),  # P(fraud | rule fires), measured on train
        "p_miss": float(y[~hit].mean()),  # P(fraud | rule silent), measured on train
        "train_precision": float(p[i]),
        "train_recall": float(r[i]),
        "train_pr_auc_single_feature": float(best[0]),
        "min_precision": min_precision,
    }


class FallbackScorer:
    """Answers from the stored rule, or from the bare prior if the rule is unavailable."""

    def __init__(self, prior: float, rule: dict | None = None):
        self.prior = float(prior)
        self.rule = rule

    @classmethod
    def load(cls, artifacts_dir: Path | str, prior: float) -> "FallbackScorer":
        """Never raises: a missing/corrupt fallback file just means 'prior only'."""
        try:
            rule = json.loads((Path(artifacts_dir) / FALLBACK_FILE).read_text())
            rule["feature"], rule["direction"], rule["score_threshold"], rule["p_hit"], rule["p_miss"]  # shape check
            return cls(prior, rule)
        except Exception as exc:
            log.warning("fallback rule unavailable (%s: %s); degraded mode will use the prior only", type(exc).__name__, exc)
            return cls(prior, None)

    def score(self, row: dict) -> tuple[float, bool, str]:
        """row: raw feature -> value (None/NaN allowed). Returns (probability, is_fraud, scoring_mode)."""
        if self.rule is not None:
            x = row.get(self.rule["feature"])
            if x is not None and math.isfinite(x):
                hit = self.rule["direction"] * x >= self.rule["score_threshold"]
                return (self.rule["p_hit"] if hit else self.rule["p_miss"]), bool(hit), "fallback_rule"
        return self.prior, False, "fallback_prior"


def evaluate_fallback(rule: dict, X: pd.DataFrame, y) -> dict:
    """Quality of the backup rule on a held-out partition (fires = rule's feature crosses its threshold)."""
    y = np.asarray(y)
    s = rule["direction"] * X[rule["feature"]].to_numpy(dtype=float)
    hit = s >= rule["score_threshold"]
    tp = int((hit & (y == 1)).sum())
    return {
        "pr_auc_single_feature": float(average_precision_score(y, s)),
        "precision": tp / max(int(hit.sum()), 1),
        "recall": tp / max(int(y.sum()), 1),
        "alerts_per_10k_txn": float(hit.mean() * 1e4),
        "tp": tp, "fp": int((hit & (y == 0)).sum()), "fn": int((~hit & (y == 1)).sum()),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    split = temporal_split(load_raw())
    (Xtr, ytr), (Xva, yva) = split_xy(split.train), split_xy(split.val)
    rule = fit_fallback(Xtr, ytr)
    val = evaluate_fallback(rule, Xva, yva)
    (ARTIFACTS_DIR / FALLBACK_FILE).write_text(json.dumps(rule, indent=2))
    (REPORTS_DIR / "fallback_eval.json").write_text(json.dumps({"rule": rule, "validation": val}, indent=2))
    log.info("fallback rule: %s  (train precision %.2f, recall %.2f)", rule["rule"], rule["train_precision"], rule["train_recall"])
    log.info("validation: precision %.3f, recall %.3f, %.1f alerts per 10k", val["precision"], val["recall"], val["alerts_per_10k_txn"])


if __name__ == "__main__":
    main()
