"""Phase 2 - metrics, operating-threshold selection, bootstrap confidence intervals, figures.

Why these metrics (fraud: ~0.13% positives)
-------------------------------------------
* Accuracy is meaningless: predicting "legit" for everything scores 99.87%.
* PR-AUC (average precision) is the headline, threshold-free metric. Its no-skill baseline is
  the fraud rate, so it is not inflated by the ~99.9% easy negatives the way ROC-AUC is.
* The *operating point* is what production runs: precision / recall / F1 / F1-macro at one
  threshold, plus the load it creates for analysts (alerts per 10k transactions) and the share
  of fraud *value* it stops.
* With only 57 (val) / 75 (test) frauds every number is noisy, so we report bootstrap 95% CIs.

CLI (re-scores the saved model on the held-out test split):  python -m src.evaluate
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

log = logging.getLogger(__name__)

PRECISION_LEVELS = (0.5, 0.7, 0.8, 0.9)

# Chart tokens (validated light palette, white surface - the report is a printed PDF).
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # sequential blue 100->700


# =============================================================================== metrics
def pr_auc(y, s) -> float:
    return float(average_precision_score(y, s))


def recall_at_precision(y, s, min_precision: float) -> float:
    """Best recall achievable by ANY threshold whose precision >= min_precision (0 if none)."""
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= min_precision
    return float(r[:-1][ok].max()) if ok.any() else 0.0


def pick_threshold(y_val, s_val, min_precision: float = 0.80) -> dict:
    """Operating-threshold policy, decided on VALIDATION data only.

    Rule: the lowest threshold (=> highest recall) whose precision is still >= `min_precision`.
    Business reading: "stop as much fraud as possible while keeping alerts at least 80% real,
    so analysts are not drowned in false positives". If no threshold can reach the precision
    floor, fall back to the F1-maximising threshold and flag `constraint_met=False`.
    A transaction is flagged when score >= threshold.
    """
    y_val, s_val = np.asarray(y_val), np.asarray(s_val)
    p, r, t = precision_recall_curve(y_val, s_val)
    p, r = p[:-1], r[:-1]  # drop the (precision=1, recall=0) sentinel; p[i], r[i] belong to t[i]
    feasible = np.flatnonzero(p >= min_precision)
    if feasible.size:
        i = int(feasible[np.argmax(r[feasible])])
        rule, met = f"max recall subject to validation precision >= {min_precision}", True
    else:
        i = int(np.argmax(2 * p * r / np.maximum(p + r, 1e-12)))
        rule, met = "fallback: max F1 (precision floor unattainable)", False
    return {
        "threshold": float(t[i]),
        "rule": rule,
        "constraint_met": met,
        "val_precision": float(p[i]),
        "val_recall": float(r[i]),
    }


def metrics_at_threshold(y, s, thr: float, amount=None) -> dict:
    """Confusion-matrix based metrics for flagging `score >= thr`."""
    y, s = np.asarray(y), np.asarray(s)
    pred = s >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred.astype(int), labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    out = {
        "threshold": float(thr),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0,
        "f1_macro": float(f1_score(y, pred.astype(int), average="macro", zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)),
        "alerts_per_10k_txn": float((tp + fp) / len(y) * 1e4),
    }
    if amount is not None:  # share of fraudulent money (not just count) that gets stopped
        amount = np.asarray(amount, dtype=float)
        total = amount[y == 1].sum()
        out["fraud_value_caught_pct"] = float(100 * amount[(y == 1) & pred].sum() / total) if total else 0.0
    return out


def full_report(y, s, thr: float, amount=None) -> dict:
    """Threshold-free + operating-point metrics for one model on one partition."""
    y, s = np.asarray(y), np.asarray(s)
    return {
        "n": int(len(y)),
        "frauds": int(y.sum()),
        "prevalence": float(y.mean()),
        "pr_auc": pr_auc(y, s),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall_at_precision": {str(p): recall_at_precision(y, s, p) for p in PRECISION_LEVELS},
        "at_operating_threshold": metrics_at_threshold(y, s, thr, amount),
    }


# =============================================================================== uncertainty
def bootstrap_ci(y, s, thr: float, n_boot: int = 500, seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs (resampling transactions) for PR-AUC and operating-point metrics.

    The threshold is held fixed - we are asking "how much would these numbers move on another
    sample of the same size?", not re-tuning the threshold.
    """
    y, s = np.asarray(y), np.asarray(s)
    flag = s >= thr
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {"pr_auc": [], "precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, sb, fb = y[idx], s[idx], flag[idx]
        if yb.sum() == 0:
            continue
        tp, fp, fn = (fb & (yb == 1)).sum(), (fb & (yb == 0)).sum(), (~fb & (yb == 1)).sum()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn)
        draws["pr_auc"].append(average_precision_score(yb, sb))
        draws["precision"].append(prec)
        draws["recall"].append(rec)
        draws["f1"].append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in draws.items()}


def paired_bootstrap_pr_auc_diff(y, s_a, s_b, n_boot: int = 500, seed: int = 42) -> dict:
    """Is model A's PR-AUC advantage over model B real? Same resamples for both -> paired."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a), np.asarray(s_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], s_a[idx]) - average_precision_score(y[idx], s_b[idx]))
    d = np.asarray(diffs)
    return {
        "mean_diff": float(d.mean()),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "share_of_resamples_a_better": float((d > 0).mean()),
    }


# =============================================================================== figures
# "full" renders standalone PNGs; "compact" redraws the SAME figure at report-column size (~3.5 in wide)
# with proportionally larger text, so it stays legible when printed at that width.
_STYLE = {"fig": 1.0, "font": 1.0}


@contextmanager
def compact_figures():
    """with compact_figures(): plot_...(...)  ->  a smaller canvas with relatively larger text."""
    old = dict(_STYLE)
    _STYLE.update(fig=0.56, font=0.8)
    try:
        yield
    finally:
        _STYLE.update(old)


def _fs(points: float) -> float:
    """Font size in the current style."""
    return points * _STYLE["font"]


def _axes(figsize=(6.4, 4.4)):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": _fs(10), "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(figsize[0] * _STYLE["fig"], figsize[1] * _STYLE["fig"]))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")  # hairline, solid, recessive
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_pr_curves(y, scores: dict, operating_points: dict, prevalence: float, path: Path, title: str) -> None:
    """Precision-recall curves for each model (first = headline model = blue) + no-skill line."""
    fig, ax = _axes()
    for (name, s), color in zip(scores.items(), (BLUE, ORANGE)):
        p, r, _ = precision_recall_curve(y, s)
        short = name.split(" (")[0] if _STYLE["fig"] < 1 else name  # shorter legend text on the small canvas
        ax.plot(r, p, color=color, lw=1.8, solid_capstyle="round", label=f"{short} (PR-AUC {pr_auc(y, s):.3f})")
        if name in operating_points:
            rec, prec = operating_points[name]
            ax.plot([rec], [prec], "o", ms=8, color=color, mec="white", mew=2, zorder=5)
    ax.axhline(prevalence, color=INK2, lw=1, label=(f"No-skill, prior ({prevalence:.2%})" if _STYLE["fig"] < 1
                                                     else f"No-skill: predict the prior ({prevalence:.2%})"))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", ls="", ms=8, color=INK2, mec="white", mew=2))
    labels.append("Operating point" if _STYLE["fig"] < 1 else "Operating point (threshold chosen on validation)")
    ax.legend(handles, labels, loc="lower left", frameon=False, fontsize=_fs(8.5), labelcolor=INK2)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, loc="left", fontsize=_fs(11), color=INK)
    _save(fig, path)


def plot_threshold_tradeoff(y_val, s_val, thr: float, min_precision: float, path: Path) -> None:
    """Precision and recall vs. threshold on VALIDATION data, with the chosen operating point."""
    p, r, t = precision_recall_curve(y_val, s_val)
    fig, ax = _axes()
    ax.plot(t, p[:-1], color=BLUE, lw=1.8, solid_capstyle="round", label="Precision")
    ax.plot(t, r[:-1], color=ORANGE, lw=1.8, solid_capstyle="round", label="Recall")
    ax.axhline(min_precision, color=GRID, lw=1)
    ax.axvline(thr, color=INK2, lw=1)
    ax.text(thr + 0.012, 0.03, f"chosen threshold {thr:.2f}", color=INK2, fontsize=_fs(8.5), va="bottom")
    ax.text(0.99, min_precision + 0.015, f"precision floor {min_precision:.0%}", color=INK2, fontsize=_fs(8.5),
            ha="right", va="bottom")
    ax.legend(loc="lower left", frameon=False, fontsize=_fs(8.5), labelcolor=INK2)
    ax.set_xlabel("Decision threshold on fraud score")
    ax.set_ylabel("Metric value")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Threshold trade-off on validation data", loc="left", fontsize=_fs(11), color=INK)
    _save(fig, path)


def plot_confusion_matrix(cm: dict, path: Path, title: str) -> None:
    """2x2 confusion matrix, shaded by row share (so rare fraud rows stay readable)."""
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
    share = mat / mat.sum(axis=1, keepdims=True)
    fig, ax = _axes(figsize=(5.2, 4.0))
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    ax.pcolormesh(share, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=3)
    ax.invert_yaxis()
    for i in range(2):
        for j in range(2):
            ink = "#ffffff" if share[i, j] > 0.5 else INK  # white/near-black by fill luminance
            pct = f"{share[i, j]:.2%}" if share[i, j] < 0.01 else f"{share[i, j]:.1%}"  # keep 0.03% readable
            ax.text(j + 0.5, i + 0.5, f"{int(mat[i, j]):,}\n{pct} of row", ha="center", va="center",
                    color=ink, fontsize=_fs(10))
    ax.set_xticks([0.5, 1.5], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0.5, 1.5], ["Actually legit", "Actually fraud"])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=_fs(11), color=INK)
    _save(fig, path)


def plot_feature_importance(names, gains, path: Path, top: int = 10) -> None:
    """Top features by LightGBM split gain, as % of total gain (single series -> no legend)."""
    gains = np.asarray(gains, dtype=float)
    order = np.argsort(gains)[::-1][:top][::-1]
    pct = 100 * gains[order] / gains.sum()
    fig, ax = _axes(figsize=(6.0, 4.0))
    ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.barh(np.arange(len(order)), pct, height=0.55, color=BLUE)
    ax.set_yticks(np.arange(len(order)), [names[i] for i in order])
    for y_pos, v in enumerate(pct):
        ax.text(v + 0.4, y_pos, f"{v:.1f}%", va="center", color=INK2, fontsize=_fs(8.5))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_xlim(0, pct.max() * 1.15)
    ax.set_title(f"Top {top} features - LightGBM", loc="left", fontsize=_fs(11), color=INK)
    _save(fig, path)


# =============================================================================== CLI
def evaluate_saved() -> dict:
    """Re-score the SAVED artifacts on the test split (proves the files round-trip correctly)."""
    import joblib

    from src.data_pipeline import ARTIFACTS_DIR, PREPROCESSOR_PATH, load_raw, split_xy, temporal_split

    pre = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    meta = json.loads((ARTIFACTS_DIR / "threshold.json").read_text())
    X, y = split_xy(temporal_split(load_raw()).test)
    scores = model.predict_proba(pre.transform(X))[:, 1]
    return full_report(y, scores, meta["threshold"], amount=X["Amount"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rep = evaluate_saved()
    log.info("TEST  PR-AUC=%.4f  ROC-AUC=%.4f", rep["pr_auc"], rep["roc_auc"])
    log.info("TEST  at operating threshold: %s", json.dumps(rep["at_operating_threshold"], indent=2))


if __name__ == "__main__":
    main()
