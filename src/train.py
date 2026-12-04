"""Phase 2 - baselines, class-weighted LightGBM, threshold selection, evaluation, serialisation.

Protocol (the test split is used exactly once, at the very end)
---------------------------------------------------------------
1. Fit preprocessing on TRAIN only (src/data_pipeline.py).
2. Baselines: prior-only DummyClassifier and class-weighted Logistic Regression.
3. LightGBM: small search over tree settings x three class-weight strengths. Early stopping and
   model selection use VALIDATION PR-AUC.
4. For every model, pick the operating threshold on VALIDATION (src/evaluate.pick_threshold).
5. Evaluate once on TEST; bootstrap CIs; write figures, metrics and artifacts.

Imbalance is handled with a class-weighted loss (`scale_pos_weight` / `class_weight`) and
threshold tuning - never by oversampling or synthetic data.

Run from the repo root:  python -m src.train
"""
from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler

from src import evaluate as ev
from src import monitor
from src.fallback import CRITICAL_FILE, FALLBACK_FILE, evaluate_fallback, find_critical_features, fit_fallback
from src.fast_inference import FastPreprocessor
from src.data_pipeline import (
    ARTIFACTS_DIR,
    MODEL_FEATURES,
    PREPROCESSOR_PATH,
    RAW_FEATURES,
    REPORTS_DIR,
    fit_preprocessor,
    load_raw,
    split_report,
    split_xy,
    temporal_split,
)

SEED = 42
MIN_PRECISION = 0.80  # operating-point policy: max recall while >= 80% of alerts are real fraud
N_TREE_CONFIGS = 4  # tree settings sampled; each is run with 3 class-weight options -> 12 trials
EARLY_STOPPING_ROUNDS = 50
N_BOOT = 500
FIG_DIR = REPORTS_DIR / "figures"

log = logging.getLogger("train")


def _scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def fit_logistic_baseline(Xtr, ytr, Xva, yva):
    """Interpretable baseline: balanced-class-weight logistic regression, C chosen on validation."""
    best = None
    for C in (0.01, 0.1, 1.0):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(Xtr, ytr)
        ap = ev.pr_auc(yva, _scores(m, Xva))
        log.info("  logistic regression C=%-5s val PR-AUC=%.4f", C, ap)
        if best is None or ap > best[0]:
            best = (ap, C, m)
    log.info("  -> chosen C=%s", best[1])
    return best[2], {"C": best[1], "class_weight": "balanced"}


def search_lightgbm(Xtr, ytr, Xva, yva):
    """12 trials = 4 sampled tree configs x {no weighting, sqrt-weighting, full weighting}.

    Running the SAME tree configs under each class-weight option makes the comparison of
    class-weight strength an apples-to-apples ablation (it goes into the report).
    """
    ratio = float((ytr == 0).sum() / (ytr == 1).sum())
    weights = {"none (1)": 1.0, "sqrt (~sqrt(neg/pos))": float(np.sqrt(ratio)), "full (neg/pos)": ratio}
    space = {
        "num_leaves": [15, 31, 63],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 10.0],
    }
    configs = list(ParameterSampler(space, n_iter=N_TREE_CONFIGS, random_state=SEED))
    trials, best = [], None
    for ci, cfg in enumerate(configs):
        for wname, spw in weights.items():
            t0 = time.time()
            model = lgb.LGBMClassifier(
                objective="binary", metric="average_precision", n_estimators=1000, learning_rate=0.05,
                subsample_freq=1, scale_pos_weight=spw, random_state=SEED, verbose=-1, **cfg,
            )
            model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva,
                      callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
            ap = ev.pr_auc(yva, _scores(model, Xva))
            row = {"config_id": ci, "class_weight": wname, "scale_pos_weight": spw, **cfg,
                   "best_iteration": int(model.best_iteration_), "val_pr_auc": ap,
                   "seconds": round(time.time() - t0, 1)}
            trials.append(row)
            log.info("  trial %2d/%d cfg=%d weight=%-22s val PR-AUC=%.4f (iters=%d, %.0fs)", len(trials),
                     N_TREE_CONFIGS * len(weights), ci, wname, ap, model.best_iteration_, row["seconds"])
            if best is None or ap > best[0]:
                best = (ap, model, row)
    return best[1], best[2], pd.DataFrame(trials)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t_start = time.time()

    # ---- 1. data + leak-free preprocessing (fit on train only) -------------------------------
    split = temporal_split(load_raw())
    (Xtr_raw, ytr), (Xva_raw, yva) = split_xy(split.train), split_xy(split.val)
    pre = fit_preprocessor(Xtr_raw)
    Xtr, Xva = pre.transform(Xtr_raw), pre.transform(Xva_raw)
    ytr, yva = ytr.to_numpy(), yva.to_numpy()
    log.info("train=%s (frauds %d)  val=%s (frauds %d)", f"{len(ytr):,}", ytr.sum(), f"{len(yva):,}", yva.sum())

    # ---- 2. baselines ------------------------------------------------------------------------
    log.info("Baseline 1: prior-only dummy (no-skill floor)")
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    log.info("Baseline 2: class-weighted logistic regression")
    logreg, lr_params = fit_logistic_baseline(Xtr, ytr, Xva, yva)

    # ---- 3. LightGBM search (class-weighted loss) --------------------------------------------
    log.info("LightGBM search (%d trials)", N_TREE_CONFIGS * 3)
    lgbm, best_row, trials = search_lightgbm(Xtr, ytr, Xva, yva)
    log.info("Best LightGBM: %s", {k: best_row[k] for k in ("class_weight", "num_leaves", "val_pr_auc")})

    # ---- 4. operating thresholds, chosen on VALIDATION only ----------------------------------
    models = {"Prior-only dummy": dummy, "Logistic regression (baseline)": logreg, "LightGBM": lgbm}
    val_scores = {n: _scores(m, Xva) for n, m in models.items()}
    thresholds = {n: ev.pick_threshold(yva, s, MIN_PRECISION) for n, s in val_scores.items()}
    for n, th in thresholds.items():
        log.info("threshold %-32s %.4f  (val precision %.3f, recall %.3f, floor met: %s)", n, th["threshold"],
                 th["val_precision"], th["val_recall"], th["constraint_met"])

    # ---- 5. TEST: touched exactly once -------------------------------------------------------
    log.info("=== Evaluating on the held-out TEST split (first and only time) ===")
    Xte_raw, yte = split_xy(split.test)
    Xte, yte, amount_te = pre.transform(Xte_raw), yte.to_numpy(), Xte_raw["Amount"].to_numpy()
    test_scores = {n: _scores(m, Xte) for n, m in models.items()}

    results = {}
    for n in models:
        thr = thresholds[n]["threshold"]
        results[n] = {
            "threshold_selection": thresholds[n],
            "validation": ev.full_report(yva, val_scores[n], thr, Xva_raw["Amount"].to_numpy()),
            "test": ev.full_report(yte, test_scores[n], thr, amount_te),
        }
    for n in ("Logistic regression (baseline)", "LightGBM"):
        results[n]["test"]["bootstrap_95ci"] = ev.bootstrap_ci(yte, test_scores[n], thresholds[n]["threshold"],
                                                               n_boot=N_BOOT, seed=SEED)
    paired = ev.paired_bootstrap_pr_auc_diff(yte, test_scores["LightGBM"],
                                             test_scores["Logistic regression (baseline)"], N_BOOT, SEED)

    ablation = (trials.groupby("class_weight")["val_pr_auc"].agg(["max", "mean"]).round(4)
                .rename(columns={"max": "best_val_pr_auc", "mean": "mean_val_pr_auc"}).reset_index())

    # ---- 6. figures --------------------------------------------------------------------------
    op = {n: (results[n]["test"]["at_operating_threshold"]["recall"],
              results[n]["test"]["at_operating_threshold"]["precision"])
          for n in ("Logistic regression (baseline)", "LightGBM")}
    curve_models = {"LightGBM": test_scores["LightGBM"],
                    "Logistic regression (baseline)": test_scores["Logistic regression (baseline)"]}
    ev.plot_pr_curves(yte, curve_models, op, float(yte.mean()), FIG_DIR / "pr_curves_test.png",
                      "Precision-recall on the held-out test split")
    ev.plot_threshold_tradeoff(yva, val_scores["LightGBM"], thresholds["LightGBM"]["threshold"], MIN_PRECISION,
                               FIG_DIR / "threshold_tradeoff_val.png")
    ev.plot_confusion_matrix(results["LightGBM"]["test"]["at_operating_threshold"], FIG_DIR / "confusion_matrix_test.png",
                             "LightGBM on test at the chosen threshold")
    booster = lgbm.booster_
    ev.plot_feature_importance(booster.feature_name(), booster.feature_importance(importance_type="gain"),
                               FIG_DIR / "feature_importance.png")

    # ---- 7. artifacts ------------------------------------------------------------------------
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pre, PREPROCESSOR_PATH)
    joblib.dump(lgbm, ARTIFACTS_DIR / "model.joblib")
    chosen = thresholds["LightGBM"]
    meta = {  # everything serving needs; deliberately contains NO test-set numbers
        "model_type": "lightgbm.LGBMClassifier",
        "threshold": chosen["threshold"],
        "threshold_rule": chosen["rule"],
        "min_precision": MIN_PRECISION,
        "validation_precision": chosen["val_precision"],
        "validation_recall": chosen["val_recall"],
        "constraint_met": chosen["constraint_met"],
        "train_fraud_rate": float(ytr.mean()),  # prior used by the degraded-mode fallback (Phase 4)
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "best_iteration": int(lgbm.best_iteration_),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (ARTIFACTS_DIR / "threshold.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    fb_rule = fit_fallback(Xtr_raw, ytr)  # degraded-mode backup rule: fitted on TRAIN only (src/fallback.py)
    (ARTIFACTS_DIR / FALLBACK_FILE).write_text(json.dumps(fb_rule, indent=2))
    # Features the model cannot do without: requests missing one are routed to the fallback (VALIDATION data)
    fast = FastPreprocessor.from_pipeline(pre)
    crit = find_critical_features(lambda A: lgbm.booster_.predict(fast.transform(A)), Xva_raw, yva)
    (ARTIFACTS_DIR / CRITICAL_FILE).write_text(json.dumps(crit, indent=2))
    log.info("critical features: %s", crit["features"])
    # Drift-monitoring reference: feature bins from TRAIN, score bins from VALIDATION (src/monitor.py)
    ref = monitor.build_reference(Xtr_raw, val_scores["LightGBM"], chosen["threshold"], monitor.top_monitored_features(lgbm))
    monitor.REFERENCE_PATH.write_text(json.dumps(ref))
    trials.to_csv(REPORTS_DIR / "hparam_search.csv", index=False)
    metrics = {
        "config": {"seed": SEED, "min_precision": MIN_PRECISION, "n_boot": N_BOOT,
                   "lightgbm_selected": {k: best_row[k] for k in best_row if k not in ("seconds",)},
                   "logistic_regression": lr_params},
        "split": split_report(split),
        "models": results,
        "lightgbm_minus_logreg_pr_auc_paired_bootstrap": paired,
        "class_weight_ablation_lightgbm": ablation.to_dict(orient="records"),
        "fallback_rule": {"rule": fb_rule, "validation": evaluate_fallback(fb_rule, Xva_raw, yva)},
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_jsonable))

    # ---- 8. console summary ------------------------------------------------------------------
    log.info("%-32s %8s %8s %9s %9s %8s", "TEST RESULTS", "PR-AUC", "ROC-AUC", "precision", "recall", "F1-macro")
    for n in models:
        t = results[n]["test"]
        o = t["at_operating_threshold"]
        log.info("%-32s %8.4f %8.4f %9.3f %9.3f %8.3f", n, t["pr_auc"], t["roc_auc"], o["precision"], o["recall"],
                 o["f1_macro"])
    log.info("Paired bootstrap PR-AUC diff (LightGBM - LogReg): %s", json.dumps(paired))
    log.info("Done in %.0fs. Artifacts in artifacts/, reports in reports/.", time.time() - t_start)


if __name__ == "__main__":
    main()
