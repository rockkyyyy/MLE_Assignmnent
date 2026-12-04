"""Redraw the report's figures at two-column size from the saved artifacts and result files.

    python -m report.make_figures        (from the repo root; needs the data, artifacts and reports/)

The standalone PNGs in reports/figures/ are drawn at full size. A two-column report prints them at
~3.5 in wide, where their text would shrink to ~5 pt, so this script redraws the same figures with
the "compact" style (smaller canvas, relatively larger text) into report/figures/. Nothing is
re-trained or re-tuned: scores come from the saved model, numbers from reports/*.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import joblib
from sklearn.linear_model import LogisticRegression

from serving import benchmark
from serving.predictor import FraudScorer
from src import drift_demo
from src import evaluate as ev
from src import monitor
from src.data_pipeline import ARTIFACTS_DIR, PREPROCESSOR_PATH, REPORTS_DIR, load_raw, split_xy, temporal_split

OUT = Path(__file__).resolve().parent / "figures"
LGBM, LOGREG = "LightGBM", "Logistic regression (baseline)"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    split = temporal_split(load_raw())
    (Xtr, ytr), (_, _), (Xte, yte) = split_xy(split.train), split_xy(split.val), split_xy(split.test)
    ytr, yte = ytr.to_numpy(), yte.to_numpy()

    scorer = FraudScorer(ARTIFACTS_DIR, n_jobs=None)
    s_te = scorer.predict_proba(Xte)

    # The logistic-regression baseline is not a saved artifact: refit it with the recorded settings and
    # verify that it reproduces the recorded test PR-AUC before drawing anything from it.
    cfg = metrics["config"]["logistic_regression"]
    pre = joblib.load(PREPROCESSOR_PATH)
    lr = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=2000, random_state=metrics["config"]["seed"])
    lr.fit(pre.transform(Xtr), ytr)
    s_lr = lr.predict_proba(pre.transform(Xte))[:, 1]
    recorded = metrics["models"][LOGREG]["test"]["pr_auc"]
    assert abs(ev.pr_auc(yte, s_lr) - recorded) < 1e-9, "refit baseline does not reproduce the recorded PR-AUC"

    op = {n: (metrics["models"][n]["test"]["at_operating_threshold"]["recall"],
              metrics["models"][n]["test"]["at_operating_threshold"]["precision"]) for n in (LGBM, LOGREG)}
    with ev.compact_figures():
        ev.plot_pr_curves(yte, {LGBM: s_te, LOGREG: s_lr}, op, float(yte.mean()), OUT / "pr_curves.png",
                          "Precision-recall, held-out test split")
        ev.plot_confusion_matrix(metrics["models"][LGBM]["test"]["at_operating_threshold"], OUT / "confusion_matrix.png",
                                 "LightGBM, test split")

        benchmark.cmd_compare(SimpleNamespace(before=str(REPORTS_DIR / "benchmark_before.json"),
                                              after=str(REPORTS_DIR / "benchmark_after.json"),
                                              fig=str(OUT / "latency_before_after.png")))

        res = monitor.evaluate_window(monitor.load_reference(), Xte, s_te)
        drift_demo._plot_psi({f: v["psi"] for f, v in res["features"].items()}, res["score"]["psi"], OUT / "drift_psi.png",
                             title="Input drift, test window vs training")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
