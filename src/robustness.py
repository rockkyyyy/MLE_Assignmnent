"""Robustness evaluation of the production scoring path.

    python -m src.robustness   ->   reports/robustness.json  +  reports/figures/robustness_missing.png

Runs on the VALIDATION split (the test split stays one-shot) and changes nothing about the model or
its threshold - it only measures. Every perturbation goes through the same `FraudScorer` the API and
the batch CLI use.

  1. Missing values  - blank k random V-features per row (k = 0..5), and the model's TOP-N features
                       (worst case). Imputation uses training medians.
  2. Extreme outliers - Amount x10 / x100 / x1000 / 1e6; one V-feature per row spiked to +/-500; every
                       V-feature at +/-900 (inside the schema limit of 1000).
  3. Time shift      - +7 days (only hour-of-day is used, so scores must not move).
  4. Malformed input - a matrix of bad payloads sent to the real API: each must be rejected cleanly.
  5. Unseen categories - not applicable: all inputs are numeric. The closest equivalent, unknown
                       fields, is rejected (part of the malformed-input matrix).
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from src import evaluate as ev
from src import monitor
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, REPORTS_DIR, V_COLS, load_raw, split_xy, temporal_split

log = logging.getLogger("robustness")
SEED = 42
MISSING_KS = (0, 1, 2, 3, 5)
N_REPEATS = 5


# =============================================================================== perturbations
def blank_random_v(X: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Set exactly k randomly chosen V-features to NaN in every row (other columns untouched)."""
    X = X.copy()
    if k == 0:
        return X
    v = np.array(X[V_COLS], dtype=float)  # a writable copy (pandas 3 returns read-only views)
    cols = rng.random(v.shape).argsort(axis=1)[:, :k]
    v[np.arange(len(v))[:, None], cols] = np.nan
    X[V_COLS] = v
    return X


def blank_features(X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = X.copy()
    X[features] = np.nan
    return X


def _metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    o = ev.metrics_at_threshold(y, p, thr)
    return {"pr_auc": ev.pr_auc(y, p), "recall": o["recall"], "precision": o["precision"],
            "alerts_per_10k": o["alerts_per_10k_txn"], "all_scores_finite": bool(np.isfinite(p).all())}


# =============================================================================== experiments
def evaluate_missing(scorer, X: pd.DataFrame, y: np.ndarray, ks=MISSING_KS, repeats=N_REPEATS, seed=SEED) -> list[dict]:
    rows = []
    for k in ks:
        runs = [_metrics(y, scorer.predict_proba(blank_random_v(X, k, np.random.default_rng(seed + r))), scorer.threshold)
                for r in range(1 if k == 0 else repeats)]
        agg = {key: float(np.mean([r[key] for r in runs])) for key in ("pr_auc", "recall", "precision", "alerts_per_10k")}
        agg["pr_auc_sd"] = float(np.std([r["pr_auc"] for r in runs]))
        rows.append({"missing_v_features_per_row": k, "repeats": len(runs), **agg})
    return rows


def evaluate_top_missing(scorer, X, y, top: list[str]) -> list[dict]:
    return [{"top_features_missing": n, "blanked": top[:n], **_metrics(y, scorer.predict_proba(blank_features(X, top[:n])), scorer.threshold)}
            for n in range(len(top) + 1)]


def evaluate_outliers(scorer, X, y) -> dict:
    base = _metrics(y, scorer.predict_proba(X), scorer.threshold)
    out = {"baseline": base, "cases": {}}
    cases = {f"Amount x{m}": X.assign(Amount=np.minimum(X["Amount"] * m, 1e6)) for m in (10, 100, 1000)}
    cases["Amount = 1,000,000 (schema limit)"] = X.assign(Amount=1e6)
    rng = np.random.default_rng(SEED)
    spiked = X.copy()
    v = np.array(spiked[V_COLS], dtype=float)
    v[np.arange(len(v)), rng.integers(0, len(V_COLS), len(v))] = rng.choice([-500.0, 500.0], len(v))
    spiked[V_COLS] = v
    cases["one random V-feature per row spiked to +/-500"] = spiked
    cases["every V-feature at +/-900"] = X.assign(**{c: rng.choice([-900.0, 900.0], len(X)) for c in V_COLS})
    for name, frame in cases.items():
        p = scorer.predict_proba(frame)
        out["cases"][name] = {**_metrics(y, p, scorer.threshold),
                              "flag_rate_vs_baseline": float(np.mean(p >= scorer.threshold) / max(np.mean(scorer.predict_proba(X) >= scorer.threshold), 1e-12))}
    return out


def _flag_metrics(y: np.ndarray, flag: np.ndarray) -> dict:
    tp, fp, fn = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
    return {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1), "alerts_per_10k": float(flag.mean() * 1e4)}


def evaluate_critical_policy(scorer, X, y) -> list[dict]:
    """The missing-critical-feature policy, before vs after.

    Blank each critical feature in EVERY validation row. 'imputed model' is the old behaviour (the model
    sees the training median and answers as usual); 'policy' is what serving does now (the fallback answers).
    """
    base = X[RAW_FEATURES].to_numpy(dtype=float)
    rows = []
    for f in scorer.critical_features:
        A = base.copy()
        A[:, RAW_FEATURES.index(f)] = np.nan
        p_model = scorer.predict_array(A)
        p_pol, flag_pol, mode = scorer.score_safe(A)
        rows.append({
            "missing_feature": f,
            "imputed_model": {**_flag_metrics(y, p_model >= scorer.threshold), "pr_auc": ev.pr_auc(y, p_model)},
            "policy_fallback": {**_flag_metrics(y, flag_pol), "pr_auc": ev.pr_auc(y, p_pol)},
            "rows_routed_to_fallback": int((mode != "model").sum()),
            "unperturbed_model": _flag_metrics(y, scorer.predict_proba(X) >= scorer.threshold),
        })
    return rows


def evaluate_time_shift(scorer, X) -> dict:
    p0, p1 = scorer.predict_proba(X), scorer.predict_proba(X.assign(Time=X["Time"] + 7 * 86400))
    return {"shift_days": 7, "max_abs_score_change": float(np.max(np.abs(p0 - p1)))}


def malformed_matrix(good: dict) -> list[dict]:
    """Send bad payloads to the real API; each must be rejected with a clean 422 (and nothing else)."""
    from fastapi.testclient import TestClient

    from serving.app import create_app

    cases = {
        "missing Time": {k: v for k, v in good.items() if k != "Time"},
        "missing Amount": {k: v for k, v in good.items() if k != "Amount"},
        "negative Amount": {**good, "Amount": -5.0},
        "Amount above 1,000,000": {**good, "Amount": 1e12},
        "negative Time": {**good, "Time": -1.0},
        "V-feature beyond +/-1000": {**good, "V1": 1e6},
        "text in a numeric field": {**good, "V1": "NOT_A_NUMBER"},
        "unknown field (stands in for an unseen category)": {**good, "amount_usd": 10.0},
        "array instead of a number": {**good, "Amount": [1, 2]},
        "6 of 28 V-features null": {**good, **{f"V{i}": None for i in range(1, 7)}},
    }
    rows = []
    with TestClient(create_app()) as c:
        for name, body in cases.items():
            r = c.post("/predict", json=body)
            rows.append({"case": name, "http_status": r.status_code, "error": r.json().get("error")})
        for token in ("NaN", "Infinity"):
            r = c.post("/predict", content=json.dumps({**good, "Amount": 0}).replace('"Amount": 0', f'"Amount": {token}'),
                       headers={"Content-Type": "application/json"})
            rows.append({"case": f"{token} in JSON body", "http_status": r.status_code, "error": r.json().get("error")})
        for name, content in (("not JSON", "{broken"), ("empty body", ""), ("JSON null", "null")):
            r = c.post("/predict", content=content, headers={"Content-Type": "application/json"})
            rows.append({"case": name, "http_status": r.status_code, "error": r.json().get("error")})
    return rows


# =============================================================================== figure
def plot_missing(random_rows: list[dict], top_rows: list[dict], path) -> None:
    import matplotlib.pyplot as plt

    from src.evaluate import AXIS, BLUE, GRID, INK, INK2, ORANGE

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    panels = (
        (axes[0], [r["missing_v_features_per_row"] for r in random_rows], random_rows, "Random V-features missing per row"),
        (axes[1], [r["top_features_missing"] for r in top_rows], top_rows, "Model's most important features missing"),
    )
    for ax, xs, rows, title in panels:
        for key, color, label in (("pr_auc", BLUE, "PR-AUC"), ("recall", ORANGE, "Recall at chosen threshold")):
            ys = [r[key] for r in rows]
            ax.plot(xs, ys, color=color, lw=1.8, marker="o", ms=6, mec="white", mew=1.5, solid_capstyle="round", label=label)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xticks(xs)
        ax.set_xlim(min(xs) - 0.3, max(xs) + 0.3)
        ax.set_xlabel("Number of features set to missing", color=INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylabel("Validation metric (higher is better)", color=INK2)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=INK2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# =============================================================================== run
def run() -> dict:
    from serving.predictor import FraudScorer

    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=None)
    X, y = split_xy(temporal_split(load_raw()).val)
    y = y.to_numpy()
    top = [f for f in monitor.top_monitored_features(joblib.load(ARTIFACTS_DIR / "model.joblib"), k=8) if f in V_COLS][:5]
    good = {c: float(X.iloc[10][c]) for c in X.columns}

    rep = {
        "evaluated_on": "validation split (57 frauds); model and threshold unchanged",
        "threshold": scorer.threshold,
        "missing_random": evaluate_missing(scorer, X, y),
        "missing_top_features": evaluate_top_missing(scorer, X, y, top),
        "outliers": evaluate_outliers(scorer, X, y),
        "critical_feature_policy": evaluate_critical_policy(scorer, X, y),
        "time_shift": evaluate_time_shift(scorer, X),
        "malformed_input_api": malformed_matrix(good),
        "unseen_categories": "not applicable - every input is numeric; unknown fields are rejected (see malformed_input_api)",
    }
    (REPORTS_DIR / "robustness.json").write_text(json.dumps(rep, indent=2))
    plot_missing(rep["missing_random"], rep["missing_top_features"], REPORTS_DIR / "figures" / "robustness_missing.png")
    _print(rep)
    return rep


def _print(rep: dict) -> None:
    print("\n1a. RANDOM V-FEATURES MISSING (mean of 5 draws)")
    for r in rep["missing_random"]:
        print(f"   k={r['missing_v_features_per_row']}  PR-AUC {r['pr_auc']:.3f} (sd {r['pr_auc_sd']:.3f})  recall {r['recall']:.3f}  precision {r['precision']:.3f}  alerts/10k {r['alerts_per_10k']:.1f}")
    print("1b. MODEL'S TOP FEATURES MISSING (worst case)")
    for r in rep["missing_top_features"]:
        print(f"   top-{r['top_features_missing']} blanked {str(r['blanked']):<34} PR-AUC {r['pr_auc']:.3f}  recall {r['recall']:.3f}  precision {r['precision']:.3f}  alerts/10k {r['alerts_per_10k']:.1f}")
    print("2.  EXTREME OUTLIERS   baseline PR-AUC %.3f recall %.3f" % (rep["outliers"]["baseline"]["pr_auc"], rep["outliers"]["baseline"]["recall"]))
    for name, c in rep["outliers"]["cases"].items():
        print(f"   {name:<48} PR-AUC {c['pr_auc']:.3f} recall {c['recall']:.3f} alerts/10k {c['alerts_per_10k']:7.1f} (x{c['flag_rate_vs_baseline']:.2f} flags) finite={c['all_scores_finite']}")
    print("2b. CRITICAL-FEATURE POLICY (feature missing in EVERY validation row)")
    for r in rep["critical_feature_policy"]:
        u, a, b = r["unperturbed_model"], r["imputed_model"], r["policy_fallback"]
        print(f"   {r['missing_feature']}: unperturbed model  recall {u['recall']:.3f} precision {u['precision']:.3f} alerts/10k {u['alerts_per_10k']:.1f}")
        print(f"        imputed model (old)  recall {a['recall']:.3f} precision {a['precision']:.3f} alerts/10k {a['alerts_per_10k']:.1f}  PR-AUC {a['pr_auc']:.3f}")
        print(f"        policy: fallback     recall {b['recall']:.3f} precision {b['precision']:.3f} alerts/10k {b['alerts_per_10k']:.1f}  PR-AUC {b['pr_auc']:.3f}  ({r['rows_routed_to_fallback']} rows routed)")
    print("3.  TIME +7 DAYS: max |score change| =", rep["time_shift"]["max_abs_score_change"])
    print("4.  MALFORMED INPUT (real API)")
    for r in rep["malformed_input_api"]:
        print(f"   {r['case']:<52} -> HTTP {r['http_status']} {r['error']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
