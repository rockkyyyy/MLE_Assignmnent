"""Experiments that show what the drift monitor does on real data and whether it catches real problems.

    python -m src.monitor demo        ->  reports/drift_report.json  +  reports/figures/drift_psi.png

A. CASE STUDY - the production reference (train features, validation scores) against the real
   validation and test windows. Finding: large input drift (the dataset has a step change at the
   24 h mark) but a stable model - so the monitor says WARN + retrain candidate, not ALERT.

B. DETECTION ABILITY - a "next-period" reference built from the validation window, then:
   * the test window as-is and in time chunks   -> should stay quiet (specificity)
   * known problems injected into the test window -> should be caught (sensitivity)
   No labels are used anywhere here; thresholds are the conventional ones in src/monitor.py and
   were not tuned on these windows.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import monitor as m
from src.data_pipeline import ARTIFACTS_DIR, REPORTS_DIR, TARGET, V_COLS, load_raw, split_xy, temporal_split

log = logging.getLogger("drift_demo")
SEED = 42


def _slim(res: dict) -> dict:
    """Window result without the 29 per-feature blocks, plus its five most-drifted features."""
    feats = res.get("features", {})
    worst = sorted(((f, round(v["psi"], 3)) for f, v in feats.items()), key=lambda t: -t[1])[:5]
    out = {k: v for k, v in res.items() if k != "features"}
    out["worst_features_by_psi"] = worst
    return out


def _chunks(df: pd.DataFrame, k: int) -> list[pd.DataFrame]:
    edges = np.linspace(0, len(df), k + 1).astype(int)
    return [df.iloc[a:b] for a, b in zip(edges[:-1], edges[1:])]


def _scenarios(ref: dict, fraud_pool: pd.DataFrame, rng: np.random.Generator) -> dict:
    sd = lambda f: ref["features"][f]["std"]  # noqa: E731

    def shift(f, k):
        return lambda d: d.assign(**{f: d[f] + k * sd(f)})

    def missing(f, frac):
        def fn(d):
            d = d.copy()
            d.loc[d.sample(frac=frac, random_state=SEED).index, f] = np.nan
            return d
        return fn

    def diffuse(d):
        cols = list(rng.choice([c for c in V_COLS if c not in ref["top_features"]], 6, replace=False))
        return d.assign(**{c: d[c] + 0.3 * sd(c) for c in cols})

    def fraud_wave(d):  # 1% of transactions replaced by real training-fraud feature vectors
        d = d.copy()
        idx = d.sample(frac=0.01, random_state=SEED).index
        d.loc[idx, m.MONITORED] = fraud_pool.sample(len(idx), replace=True, random_state=SEED)[m.MONITORED].to_numpy()
        return d

    return {
        "V10 mean +1.0 sd (top feature)": shift("V10", 1.0),
        "V10 mean +0.3 sd (mild, top feature)": shift("V10", 0.3),
        "V20 mean +1.0 sd (non-top feature)": shift("V20", 1.0),
        "6 non-top features +0.3 sd (diffuse)": diffuse,
        "Amount x3 (price level change)": lambda d: d.assign(Amount=d["Amount"] * 3),
        "V4 missing in 20% of rows (upstream bug)": missing("V4", 0.20),
        "V10 stuck at 0 (silent pipeline break)": lambda d: d.assign(V10=0.0),
        "fraud wave: 1% of rows look like known fraud": fraud_wave,
    }


def run() -> dict:
    from serving.predictor import FraudScorer

    split = temporal_split(load_raw())
    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=None)
    (Xtr, ytr), (Xva, _), (Xte, _) = split_xy(split.train), split_xy(split.val), split_xy(split.test)
    score = scorer.predict_proba
    prod_ref = m.load_reference()
    top = prod_ref["top_features"]
    report: dict = {"thresholds": prod_ref["thresholds"], "top_features": top}

    # ---------------------------------------------------------------- A. real windows, production reference
    held = pd.concat([Xva, Xte])
    A = {"validation window (33-40 h)": _slim(m.evaluate_window(prod_ref, Xva, score(Xva))),
         "test window (40-48 h)": _slim(m.evaluate_window(prod_ref, Xte, score(Xte)))}
    for i, c in enumerate(_chunks(held, 4), 1):
        A[f"held-out chunk {i} of 4 (~3.7 h each)"] = _slim(m.evaluate_window(prod_ref, c, score(c)))
    report["A_real_windows_vs_production_reference"] = A
    full_test = m.evaluate_window(prod_ref, Xte, score(Xte))
    psi_test = {f: v["psi"] for f, v in full_test["features"].items()}

    # ---------------------------------------------------------------- B. detection ability
    ref = m.build_reference(Xva, score(Xva), scorer.threshold, top)  # reference = the period just before 'test'
    B: dict = {"reference": "validation window", "current": "test window"}
    base = m.evaluate_window(ref, Xte, score(Xte))
    B["clean_test_window"] = _slim(base)
    B["clean_time_chunks"] = [_slim(m.evaluate_window(ref, c, score(c))) for c in _chunks(Xte, 4)]
    null = [m.evaluate_window(ref, Xte.sample(10_000, random_state=i))["status"] for i in range(30)]
    B["null_control_random_10k_subsamples"] = {s: null.count(s) for s in sorted(set(null))}

    fraud_pool = Xtr[ytr.to_numpy() == 1]
    rng = np.random.default_rng(SEED)
    inj = {}
    for name, fn in _scenarios(ref, fraud_pool, rng).items():
        X = fn(Xte)
        r = m.evaluate_window(ref, X, score(X))
        inj[name] = {**_slim(r), "detected": r["status"] != "ok" or r["retrain_candidate"]}
    B["injected_problems"] = inj
    report["B_detection_ability"] = B

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "drift_report.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    _plot_psi(psi_test, full_test["score"]["psi"], REPORTS_DIR / "figures" / "drift_psi.png")
    _print(report)
    return report


def _plot_psi(psi_by_feature: dict, score_psi: float, path, title: str | None = None) -> None:
    from src.evaluate import BLUE, INK, INK2, _axes, _fs, _save
    import numpy as np

    items = sorted(psi_by_feature.items(), key=lambda kv: kv[1])[-12:]  # 12 most drifted, largest on top
    fig, ax = _axes(figsize=(6.4, 4.6))
    ax.grid(False)
    ax.grid(axis="x", color="#e7e7e7", linewidth=1)
    ax.barh(np.arange(len(items)), [v for _, v in items], height=0.55, color=BLUE)
    ax.set_yticks(np.arange(len(items)), [f for f, _ in items])
    top_y = len(items) - 1
    for x_line, label, y_label in ((m.PSI_WARN, f"warn at {m.PSI_WARN:.2f}", top_y + 1.6),
                                   (m.PSI_ALERT, f"alert at {m.PSI_ALERT:.2f}", top_y + 0.95)):
        ax.plot([x_line, x_line], [-0.6, y_label - 0.25], color=INK2, lw=1)  # line stops under its own label
        ax.text(x_line + 0.015, y_label, label, color=INK2, fontsize=_fs(8.5), va="center")
    ax.set_ylim(-0.6, top_y + 2.1)
    for y, (_, v) in enumerate(items):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", color=INK2, fontsize=_fs(8.5), zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))  # keeps the number legible over a threshold line
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Population Stability Index vs training data")
    ax.set_xlim(0, max(v for _, v in items) * 1.15)
    ax.set_title(title or f"Input drift of the test window (model score PSI only {score_psi:.3f})", loc="left", fontsize=_fs(11), color=INK)
    _save(fig, path)


def _print(rep: dict) -> None:
    print("\nA. REAL WINDOWS vs PRODUCTION REFERENCE (train features, validation scores)")
    for name, r in rep["A_real_windows_vs_production_reference"].items():
        s = r.get("score", {})
        print(f"  {name:<34} {r['status']:<6} retrain_candidate={str(r['retrain_candidate']):<5} features_alert={r['n_features_alert']:<2} "
              f"score_PSI={s.get('psi', float('nan')):.3f} alert_rate_x={s.get('flag_rate_ratio', float('nan')):.2f}  worst={r['worst_features_by_psi'][:3]}")
    B = rep["B_detection_ability"]
    c = B["clean_test_window"]
    print(f"\nB. NEXT-PERIOD REFERENCE (validation) vs TEST WINDOW")
    print(f"  clean test window                  {c['status']:<6} retrain_candidate={c['retrain_candidate']} score_PSI={c['score']['psi']:.3f}")
    print("  clean time chunks                  " + ", ".join(x["status"] for x in B["clean_time_chunks"]))
    print(f"  null control (30 random 10k)      {B['null_control_random_10k_subsamples']}")
    print("  injected problems:")
    for name, r in B["injected_problems"].items():
        s = r.get("score", {})
        print(f"    {name:<46} {r['status']:<6} retrain={str(r['retrain_candidate']):<5} detected={str(r['detected']):<5} "
              f"alert_feats={r['n_features_alert']:<2} score_PSI={s.get('psi', float('nan')):.3f} alert_rate_x={s.get('flag_rate_ratio', float('nan')):.2f}")
