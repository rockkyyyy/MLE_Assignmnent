"""Drift monitoring: PSI + KS against stored training reference statistics.

What is monitored, and why
--------------------------
* INPUT drift  - PSI and a KS statistic per raw feature (V1..V28, Amount) vs the TRAINING data.
  Labels arrive late in fraud (chargebacks take weeks), so input and score drift are the only
  signals available in real time.
* SCORE drift  - PSI of the model's score distribution, and the alert (flag) rate vs the rate
  seen on the validation split. Reference = validation, because training-set scores are
  in-sample and unrealistically extreme.
* DATA QUALITY - share of missing values per feature.
* `Time` is deliberately NOT monitored: it is a clock. With a 48-hour history, any two windows
  cover different hours of the day, so "drift" in it would be an artefact of the window, not of
  the world. Monitor hour-of-day only with windows that span full days.

Empirical note (see reports/drift_report.json): the real dataset has a genuine step change at the
24 h mark (e.g. V1 mean -0.25 -> +0.3, V3 +0.65 -> -0.7). Against a mostly-day-1 training
reference, the day-2 validation/test windows show PSI > 1 on V1/V3, yet the model's score PSI
stays ~0.00-0.02 and its alert rate within 1.3x. Hence the tiers below: input drift alone is a
WARN (investigate, retrain candidate if it persists); only a change in model behaviour is an ALERT.

The reference holds aggregates only (bin edges, proportions, quantiles) - never raw transactions.

Thresholds (single source of truth; the report quotes these)
------------------------------------------------------------
PSI  <0.10 stable | 0.10-0.25 moderate (warn) | >=0.25 significant (alert)   [industry convention]
KS D  >=0.10 warn | >=0.20 alert   - effect-size cut-offs on the D statistic. p-values are not
      used: with ~50k rows every tiny difference is "significant".

CLI (repo root):
    python -m src.monitor build                      build artifacts/reference_stats.json
    python -m src.monitor check --input new.csv      score a window and report its drift status
    python -m src.monitor demo                       validation experiments -> reports/drift_report.json
Exit codes of `check`: 0 ok | 10 warn | 20 alert | 1 error.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    V_COLS,
    load_raw,
    split_xy,
    temporal_split,
)

log = logging.getLogger("monitor")

MONITORED = [*V_COLS, "Amount"]
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_WARN, KS_ALERT = 0.10, 0.20
MISSING_WARN, MISSING_ALERT = 0.02, 0.10
STD_COLLAPSE = 0.10  # current std below this fraction of the reference std = feature went (near) constant
FLAG_RATE_BAND = (0.5, 2.0)  # observed/expected alert rate outside this band -> alert
ALERT_FEATURE_COUNT = 3  # this many features in alert -> retrain review
N_TOP_FEATURES = 5  # drift on any of the model's top features escalates immediately
MIN_WINDOW_ROWS = 1_000
MIN_EXPECTED_FLAGS = 20  # judge the alert-rate band only if the window should hold at least this many alerts
N_BINS = 10
N_KS_QUANTILES = 200
EPS = 1e-4  # floor for empty bins in PSI
REFERENCE_PATH = ARTIFACTS_DIR / "reference_stats.json"
_SEVERITY = {"ok": 0, "warn": 1, "alert": 2}


# =============================================================================== statistics
def bin_edges(x: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Interior decile edges of the reference data (duplicates removed for heavily tied features)."""
    return np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))


def proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
    return counts / counts.sum()


def psi(ref_p: np.ndarray, cur_p: np.ndarray, eps: float = EPS) -> float:
    """Population Stability Index: sum((cur - ref) * ln(cur / ref)) over bins (empty bins floored at eps)."""
    ref, cur = np.clip(ref_p, eps, None), np.clip(cur_p, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def ks_distance(cur: np.ndarray, ref_quantiles: np.ndarray) -> float:
    """KS statistic D = max |F_cur - F_ref|, with F_ref reconstructed from stored reference quantiles.

    Evaluated at the reference quantile grid (0.5% resolution), so no raw reference rows are kept.
    Tied quantiles (e.g. many Amount == 0) use the right-most probability, matching the true ECDF.
    """
    q = np.asarray(ref_quantiles)
    f_ref = (np.searchsorted(q, q, side="right") - 1) / (len(q) - 1)
    f_cur = np.searchsorted(np.sort(cur), q, side="right") / len(cur)
    return float(np.max(np.abs(f_cur - f_ref)))


def _severity_from(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


# =============================================================================== reference
def top_monitored_features(model, k: int = N_TOP_FEATURES) -> list[str]:
    """Raw features behind the model's highest-gain inputs (log_amount -> Amount; clock features skipped)."""
    names, gain = model.booster_.feature_name(), model.booster_.feature_importance(importance_type="gain")
    ranked = [("Amount" if n == "log_amount" else str(n)) for n in np.array(names)[np.argsort(gain)[::-1]]]
    return [n for n in ranked if n in MONITORED][:k]


def build_reference(X_train: pd.DataFrame, val_scores: np.ndarray, threshold: float, top_features: list[str]) -> dict:
    """Aggregate reference statistics: per-feature bins/quantiles from TRAIN, score bins from VALIDATION."""
    feats = {}
    for f in MONITORED:
        x = X_train[f].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        edges = bin_edges(x)
        feats[f] = {
            "edges": edges.tolist(),
            "proportions": proportions(x, edges).tolist(),
            "ks_quantiles": np.quantile(x, np.linspace(0, 1, N_KS_QUANTILES + 1)).tolist(),
            "mean": float(x.mean()), "std": float(x.std()),
        }
    s_edges = bin_edges(val_scores)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference_rows": int(len(X_train)),
        "features": feats,
        "score": {"edges": s_edges.tolist(), "proportions": proportions(val_scores, s_edges).tolist(),
                  "threshold": float(threshold),  # the model decision threshold this reference was built for
                  "expected_flag_rate": float((val_scores >= threshold).mean()), "reference_partition": "validation"},
        "top_features": top_features,
        "thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT, "ks_warn": KS_WARN, "ks_alert": KS_ALERT,
                       "missing_warn": MISSING_WARN, "missing_alert": MISSING_ALERT, "flag_rate_band": FLAG_RATE_BAND,
                       "alert_feature_count": ALERT_FEATURE_COUNT, "min_window_rows": MIN_WINDOW_ROWS},
    }


def load_reference(path: Path | str = REFERENCE_PATH) -> dict:
    return json.loads(Path(path).read_text())


# =============================================================================== evaluation
def evaluate_window(ref: dict, X: pd.DataFrame, scores: np.ndarray | None = None) -> dict:
    """Compare one window of raw transactions (and optionally its model scores) with the reference.

    Decision rule (labels are weeks late in fraud, so tiers separate "the world moved" from "the model broke")
      alert  - the model's own behaviour changed or it is going blind: score PSI >= 0.25, OR the alert rate is
               outside [0.5x, 2x] of expected (only judged when the window should contain >= 20 alerts), OR a
               top-5 model feature is >= 10% missing or has collapsed to a near-constant (std < 10% of
               the reference).   -> page / ticket now.
      warn   - input drift or data-quality issues without score impact: any feature at PSI >= 0.10 or KS D >= 0.10
               or >= 2% missing, or score PSI >= 0.10.   -> investigate.
      ok     - otherwise.        `insufficient_data` below MIN_WINDOW_ROWS rows (too noisy to judge).
    `retrain_candidate` is raised by an alert OR by severe feature drift (>= 3 features at PSI >= 0.25, or any
    top-5 feature). One window never retrains anything: the scheduler requires it to persist (see README / report).
    """
    n = len(X)
    if n < MIN_WINDOW_ROWS:
        return {"status": "insufficient_data", "rows": n, "reasons": [f"only {n} rows (< {MIN_WINDOW_ROWS})"]}

    features, reasons = {}, []
    for f in ref["features"]:
        r = ref["features"][f]
        x = X[f].to_numpy(dtype=float)
        finite = np.isfinite(x)
        missing = float(1 - finite.mean())
        xv = x[finite]
        if xv.size < MIN_WINDOW_ROWS // 2:
            sev, p, k, shift, std_ratio = "alert", float("nan"), float("nan"), float("nan"), float("nan")
            reasons.append(f"{f}: too few valid values ({xv.size})")
        else:
            p = psi(np.asarray(r["proportions"]), proportions(xv, np.asarray(r["edges"])))
            k = ks_distance(xv, np.asarray(r["ks_quantiles"]))
            shift = float((xv.mean() - r["mean"]) / r["std"]) if r["std"] > 0 else 0.0
            std_ratio = float(xv.std() / r["std"]) if r["std"] > 0 else 1.0
            sev = max((_severity_from(p, PSI_WARN, PSI_ALERT), _severity_from(k, KS_WARN, KS_ALERT),
                       _severity_from(missing, MISSING_WARN, MISSING_ALERT),
                       "alert" if std_ratio < STD_COLLAPSE else "ok"), key=_SEVERITY.get)
        features[f] = {"psi": p, "ks": k, "missing_rate": missing, "mean_shift_in_ref_std": shift,
                       "std_ratio": std_ratio, "severity": sev}
        if sev != "ok":
            reasons.append(f"{f}: PSI {p:.3f}, KS {k:.3f}, missing {missing:.1%}, std x{std_ratio:.2f} -> {sev}")

    out: dict = {"rows": n, "features": features}
    n_alert = sum(v["severity"] == "alert" for v in features.values())
    n_warn = sum(v["severity"] == "warn" for v in features.values())
    top_alert = [f for f in ref["top_features"] if features[f]["severity"] == "alert"]
    severe_feature_drift = bool(top_alert) or n_alert >= ALERT_FEATURE_COUNT
    if top_alert:
        reasons.append(f"top-{len(ref['top_features'])} model feature(s) in severe drift: {top_alert}")
    if n_alert >= ALERT_FEATURE_COUNT:
        reasons.append(f"{n_alert} features in severe drift (>= {ALERT_FEATURE_COUNT})")

    alert = False
    blind = [f for f in ref["top_features"]
             if features[f]["missing_rate"] >= MISSING_ALERT or features[f]["std_ratio"] < STD_COLLAPSE]
    if blind:  # a key input is mostly absent or stuck at a constant: the model is effectively guessing
        alert = True
        reasons.append(f"top feature(s) missing >= {MISSING_ALERT:.0%} or collapsed to a constant: {blind}")

    score_warn = False
    if scores is not None:
        s = ref["score"]
        scores = np.asarray(scores)
        sp = psi(np.asarray(s["proportions"]), proportions(scores, np.asarray(s["edges"])))
        flag_rate = float(np.mean(scores >= s["threshold"]))
        ratio = flag_rate / s["expected_flag_rate"] if s["expected_flag_rate"] > 0 else float("inf")
        out["score"] = {"psi": sp, "flag_rate": flag_rate, "expected_flag_rate": s["expected_flag_rate"],
                        "flag_rate_ratio": ratio}
        if sp >= PSI_ALERT:
            alert = True
            reasons.append(f"score PSI {sp:.3f} >= {PSI_ALERT}")
        elif sp >= PSI_WARN:
            score_warn = True
            reasons.append(f"score PSI {sp:.3f} >= {PSI_WARN}")
        if s["expected_flag_rate"] * n >= MIN_EXPECTED_FLAGS:  # else the count is dominated by chance
            if not FLAG_RATE_BAND[0] <= ratio <= FLAG_RATE_BAND[1]:
                alert = True
                reasons.append(f"alert rate {ratio:.2f}x expected (band {FLAG_RATE_BAND[0]}-{FLAG_RATE_BAND[1]}x)")
        else:
            out["score"]["flag_rate_check"] = f"skipped: window expects < {MIN_EXPECTED_FLAGS} alerts, too few to judge"

    out["n_features_alert"], out["n_features_warn"] = n_alert, n_warn
    out["status"] = "alert" if alert else "warn" if (n_alert or n_warn or score_warn) else "ok"
    out["retrain_candidate"] = alert or severe_feature_drift
    out["reasons"] = reasons
    return out


# =============================================================================== CLI
def _load_runtime():
    """Scorer + reference. Serving imports are lazy so the statistics above stay free of the serving layer."""
    from serving.predictor import FraudScorer

    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=None)
    ref = load_reference()
    if abs(ref["score"]["threshold"] - scorer.threshold) > 1e-12:
        raise RuntimeError("reference_stats.json was built for a different model/threshold - run `python -m src.monitor build`")
    return scorer, ref


def cmd_build(_a) -> None:
    import joblib

    from serving.predictor import FraudScorer

    split = temporal_split(load_raw())
    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=None)
    Xva, _ = split_xy(split.val)
    ref = build_reference(split_xy(split.train)[0], scorer.predict_proba(Xva), scorer.threshold,
                          top_monitored_features(joblib.load(ARTIFACTS_DIR / "model.joblib")))
    REFERENCE_PATH.write_text(json.dumps(ref))
    log.info("wrote %s (%.0f KB) | expected flag rate %.4f%% | top features %s", REFERENCE_PATH.name,
             REFERENCE_PATH.stat().st_size / 1024, 100 * ref["score"]["expected_flag_rate"], ref["top_features"])


def cmd_check(a) -> int:
    from serving.predictor import SchemaError, validate_frame

    try:
        scorer, ref = _load_runtime()
        numeric, reason = validate_frame(pd.read_csv(a.input))
    except (SchemaError, RuntimeError, FileNotFoundError, pd.errors.EmptyDataError) as exc:
        log.error("%s", exc)
        return 1
    ok = reason.isna()
    res = evaluate_window(ref, numeric[ok], scorer.predict_proba(numeric[ok]) if ok.any() else None)
    res["rows_rejected_by_validation"] = int((~ok).sum())
    slim = {k: v for k, v in res.items() if k != "features"}
    slim["worst_features"] = sorted(((f, round(v["psi"], 3)) for f, v in res.get("features", {}).items()),
                                    key=lambda t: -t[1])[:5]
    print(json.dumps(slim, indent=2))
    return {"ok": 0, "warn": 10, "alert": 20}.get(res["status"], 1)


def cmd_demo(_a) -> None:
    from src import drift_demo

    drift_demo.run()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    c = sub.add_parser("check")
    c.add_argument("--input", required=True)
    c.set_defaults(fn=cmd_check)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
