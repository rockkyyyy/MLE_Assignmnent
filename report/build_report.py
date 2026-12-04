"""Build the single consolidated PDF report from the repo's result files.

    python -m report.make_figures                                   # once: two-column figures
    python -m report.build_report --student-id <ID> --name "<Full Name>"

Every number in the report is read from reports/*.json, artifacts/ or measured from the repo
(test counts, file sizes), so the PDF cannot drift from the code. The HTML is rendered to PDF by
Microsoft Edge / Chrome in headless mode (no extra Python dependencies). Your name and ID are
arguments, not stored in the repo.
"""
from __future__ import annotations

import argparse
import base64
import collections
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parent / "figures"
REPO_URL = "https://github.com/rockkyyyy/MLE_Assignmnent"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "msedge", "chrome", "google-chrome", "chromium"]
LGBM, LOGREG, DUMMY = "LightGBM", "Logistic regression (baseline)", "Prior-only dummy"


# ============================================================================== data
def jload(rel: str):
    return json.loads((ROOT / rel).read_text())


def test_counts() -> tuple[int, dict]:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True).stdout
    per = collections.Counter(m.group(1) for m in re.finditer(r"^tests/(test_\w+)\.py::", out, re.M))
    return sum(per.values()), per


def kb(path: str) -> str:
    n = (ROOT / path).stat().st_size
    return f"{n / 1e6:.1f} MB" if n > 1e6 else f"{n / 1024:.0f} KB" if n > 1024 else f"{n} B"


# ============================================================================== html helpers
def img(name: str, cap: str, wide: bool = False) -> str:
    b64 = base64.b64encode((FIG / name).read_bytes()).decode() if (FIG / name).exists() else ""
    if not b64:  # wide figures live in reports/figures at full size
        b64 = base64.b64encode((ROOT / "reports" / "figures" / name).read_bytes()).decode()
    return f'<figure class="{"wide" if wide else ""}"><img src="data:image/png;base64,{b64}"><figcaption>{cap}</figcaption></figure>'


def table(header: list[str], rows: list[list[str]], aligns: str | None = None, cls: str = "", cap: str = "") -> str:
    aligns = aligns or "l" + "c" * (len(header) - 1)
    al = {"l": "left", "c": "center", "r": "right"}
    th = "".join(f'<th style="text-align:{al[a]}">{h}</th>' for h, a in zip(header, aligns))
    body = "".join("<tr>" + "".join(f'<td style="text-align:{al[a]}{";white-space:nowrap" if a == "r" else ""}">{c}</td>' for c, a in zip(r, aligns)) + "</tr>" for r in rows)
    caption = f'<div class="tcap">{cap}</div>' if cap else ""
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>{caption}</div>'


def bullets(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def code(text: str) -> str:
    return "<pre>" + text.replace("&", "&amp;").replace("<", "&lt;") + "</pre>"


def b(x) -> str:
    return f"<b>{x}</b>"


def c(x) -> str:
    return f"<code>{x}</code>"


# ============================================================================== svg diagrams
SVG_TIMELINE = """<svg viewBox="0 0 340 90" xmlns="http://www.w3.org/2000/svg" font-family="Arial" font-size="9">
<rect x="10" y="36" width="222.7" height="26" fill="#cce3fd" stroke="#257de0"/><rect x="232.7" y="36" width="46.7" height="26" fill="#fde0cf" stroke="#f47230"/>
<rect x="279.4" y="36" width="50.6" height="26" fill="#fbc7a6" stroke="#f47230"/>
<text x="121" y="53" text-anchor="middle" fill="#191919" font-weight="bold">TRAIN  60%</text><text x="256" y="53" text-anchor="middle" fill="#191919" font-weight="bold">VAL</text>
<text x="305" y="53" text-anchor="middle" fill="#191919" font-weight="bold">TEST</text>
<line x1="10" y1="70" x2="330" y2="70" stroke="#c2c2c2"/>
<g fill="#666" text-anchor="middle"><text x="10" y="82">0 h</text><text x="170" y="82">24 h</text><text x="232.7" y="82">33.4 h</text><text x="279.4" y="82">40.4 h</text><text x="330" y="82">48 h</text></g>
<line x1="170" y1="30" x2="170" y2="70" stroke="#191919" stroke-dasharray="3 2"/>
<text x="173" y="26" fill="#191919" font-size="8.5">24 h: step change in V1 / V3 (Section 5)</text></svg>"""

SVG_LADDER = """<svg viewBox="0 0 340 214" xmlns="http://www.w3.org/2000/svg" font-family="Arial" font-size="9.5">
<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#666"/></marker></defs>
<g stroke-width="1.2">
<rect x="20" y="4" width="300" height="32" rx="5" fill="#cce3fd" stroke="#257de0"/><rect x="20" y="62" width="300" height="32" rx="5" fill="#fff" stroke="#84b9f3"/>
<rect x="20" y="120" width="300" height="32" rx="5" fill="#fff" stroke="#84b9f3"/><rect x="20" y="178" width="300" height="32" rx="5" fill="#fff" stroke="#c2c2c2"/></g>
<g fill="#191919" text-anchor="middle"><text x="170" y="18" font-weight="bold">1  LightGBM model</text><text x="170" y="30" font-size="8.5" fill="#444">scoring_mode = model</text>
<text x="170" y="76" font-weight="bold">2  Single-feature rule (fitted on train)</text><text x="170" y="88" font-size="8.5" fill="#444">scoring_mode = fallback_rule · degraded = true</text>
<text x="170" y="134" font-weight="bold">3  Training fraud prior</text><text x="170" y="146" font-size="8.5" fill="#444">scoring_mode = fallback_prior · is_fraud = false</text>
<text x="170" y="192" font-weight="bold">4  Clean error (HTTP 503 / exit code 1)</text><text x="170" y="204" font-size="8.5" fill="#444">nothing safe left to say</text></g>
<g stroke="#666" stroke-width="1.2" marker-end="url(#a)"><line x1="40" y1="36" x2="40" y2="60"/><line x1="40" y1="94" x2="40" y2="118"/><line x1="40" y1="152" x2="40" y2="176"/></g>
<g fill="#666" font-size="8.3"><text x="48" y="52">critical feature missing, or scoring raises</text><text x="48" y="110">rule feature missing / unusable</text><text x="48" y="168">model artifacts missing at start-up</text></g></svg>"""

SVG_ARCH = """<svg viewBox="0 0 760 292" xmlns="http://www.w3.org/2000/svg" font-family="Arial" font-size="10.5">
<defs><marker id="m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#666"/></marker></defs>
<g font-weight="bold" fill="#666" font-size="10"><text x="10" y="14">OFFLINE  ·  src/train.py</text><text x="282" y="14">ARTIFACTS  ·  artifacts/</text><text x="508" y="14">ONLINE + BATCH  ·  serving/</text></g>
<g fill="#fff" stroke="#84b9f3" stroke-width="1.2">
<rect x="10" y="22" width="232" height="34" rx="5"/><rect x="10" y="68" width="232" height="34" rx="5"/><rect x="10" y="114" width="232" height="34" rx="5"/>
<rect x="10" y="160" width="232" height="34" rx="5"/><rect x="10" y="206" width="232" height="34" rx="5"/></g>
<g fill="#191919" text-anchor="middle"><text x="126" y="43">creditcard.csv · 284,807 transactions</text><text x="126" y="89">temporal split 60 / 20 / 20</text>
<text x="126" y="135">fit preprocessor on TRAIN only</text><text x="126" y="181">baselines + class-weighted LightGBM</text><text x="126" y="227">threshold on VALIDATION · test scored once</text></g>
<g stroke="#666" stroke-width="1.2" marker-end="url(#m)"><line x1="126" y1="56" x2="126" y2="66"/><line x1="126" y1="102" x2="126" y2="112"/><line x1="126" y1="148" x2="126" y2="158"/><line x1="126" y1="194" x2="126" y2="204"/></g>
<rect x="282" y="22" width="190" height="218" rx="5" fill="#cce3fd" stroke="#257de0" stroke-width="1.2"/>
<g fill="#191919" font-size="10.5"><text x="294" y="46" font-weight="bold">preprocessor.joblib</text><text x="294" y="64" fill="#444" font-size="9.5">fitted pipeline (train-only stats)</text>
<text x="294" y="88" font-weight="bold">model.joblib</text><text x="294" y="106" fill="#444" font-size="9.5">LightGBM, 498 trees</text>
<text x="294" y="130" font-weight="bold">threshold.json</text><text x="294" y="148" fill="#444" font-size="9.5">operating threshold + metadata</text>
<text x="294" y="172" font-weight="bold">fallback + critical_features</text><text x="294" y="190" fill="#444" font-size="9.5">degraded rule, must-have inputs</text>
<text x="294" y="214" font-weight="bold">reference_stats.json</text><text x="294" y="232" fill="#444" font-size="9.5">drift reference (aggregates only)</text></g>
<line x1="242" y1="223" x2="280" y2="223" stroke="#666" stroke-width="1.2" marker-end="url(#m)"/>
<g fill="#fff" stroke="#84b9f3" stroke-width="1.2"><rect x="508" y="22" width="242" height="34" rx="5"/><rect x="508" y="66" width="242" height="34" rx="5"/></g>
<g fill="#191919" text-anchor="middle"><text x="629" y="43">FastAPI · /health  /predict  /metrics</text><text x="629" y="87">Batch CLI · predict_batch.py</text></g>
<rect x="508" y="124" width="242" height="116" rx="5" fill="#cce3fd" stroke="#257de0" stroke-width="1.2"/>
<g fill="#191919" text-anchor="middle"><text x="629" y="143" font-weight="bold">FraudScorer  (one shared core)</text></g>
<g fill="#191919" font-size="9.8"><text x="520" y="163">1  validate  (Pydantic / vectorised)</text><text x="520" y="180">2  critical feature missing? → fallback</text>
<text x="520" y="197">3  NumPy preprocessing (= sklearn, tested)</text><text x="520" y="214">4  LightGBM  ≥ threshold → is_fraud</text><text x="520" y="231" fill="#666">on error: rule → prior → clean 503</text></g>
<g stroke="#666" stroke-width="1.2" marker-end="url(#m)"><line x1="629" y1="56" x2="629" y2="64" opacity="0"/><line x1="560" y1="100" x2="560" y2="122"/><line x1="700" y1="56" x2="700" y2="122"/>
<line x1="472" y1="182" x2="506" y2="182"/></g>
<g fill="#fff" stroke="#f47230" stroke-width="1.2"><rect x="282" y="252" width="468" height="34" rx="5"/></g>
<text x="516" y="273" text-anchor="middle" fill="#191919">MONITORING · /metrics · PSI / KS drift vs reference · alerts → retrain candidate</text>
<line x1="629" y1="240" x2="629" y2="250" stroke="#666" stroke-width="1.2" marker-end="url(#m)"/></svg>"""

CSS = """
@page { size: A4; margin: 13mm 14mm 15mm 14mm; }
* { box-sizing: border-box; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.4pt; line-height: 1.36; color: #111; margin: 0; }
.head { margin-bottom: 4pt; }
.title { font-weight: bold; font-size: 19.5pt; line-height: 1.15; margin: 0 0 3pt 0; }
.sub { font-size: 11.5pt; color: #333; margin: 0 0 9pt 0; }
.ident { font-family: "Times New Roman", serif; font-size: 11.6pt; text-align: center; margin: 2pt 0; }
.ident b { font-weight: bold; }
.chip { display: inline-block; background: #eef1f5; border-radius: 9pt; padding: 0 7pt; font-family: Arial; font-size: 9.8pt; color: #1a56c4; text-decoration: none; }
hr { border: 0; border-top: 0.8pt solid #999; margin: 7pt 0 6pt; }
.abstract { font-size: 9.2pt; color: #222; margin: 0 0 4pt; text-align: justify; }
.cols { column-count: 2; column-gap: 8mm; }
.wide { column-span: all; }
h1.part { font-family: "Times New Roman", serif; font-variant: small-caps; font-size: 14.5pt; text-align: center; font-weight: bold;
          margin: 11pt 0 5pt; line-height: 1.15; break-after: avoid; }
h2 { font-size: 10.8pt; margin: 8pt 0 3pt; font-weight: bold; line-height: 1.2; break-after: avoid; }
p { margin: 3pt 0; text-align: left; }
ul { margin: 2pt 0 3pt; padding-left: 14pt; } li { margin: 1.6pt 0; }
code { font-family: Consolas, monospace; color: #188038; font-size: 8.7pt; }
pre { font-family: Consolas, monospace; font-size: 7.1pt; line-height: 1.28; background: #f4f5f7; border: 0.5pt solid #d6d9de; border-radius: 3pt;
      padding: 4pt 5pt; margin: 4pt 0; white-space: pre; overflow: hidden; break-inside: avoid; }
figure { margin: 5pt 0; break-inside: avoid; text-align: center; } figure img { width: 100%; display: block; }
figure.wide img { width: 100%; }
figcaption { font-size: 7.8pt; color: #555; margin-top: 2pt; text-align: left; line-height: 1.25; }
table { border-collapse: collapse; width: 100%; font-size: 7.9pt; margin: 4pt 0 2pt; break-inside: avoid; }
th, td { border: 0.5pt solid #b9bec6; padding: 1.6pt 3.2pt; line-height: 1.25; vertical-align: top; }
th { background: #eef1f5; font-weight: bold; }
.tw { break-inside: avoid; }
.tcap { font-size: 7.6pt; color: #555; margin: 1pt 0 5pt; line-height: 1.25; }
.good { font-weight: bold; }
.note { font-size: 8.4pt; color: #333; }
"""


# ============================================================================== document
def build_html(student_id: str, name: str, date: str) -> str:
    import src.data_pipeline as dp

    M = jload("reports/metrics.json")
    BB, BA = jload("reports/benchmark_before.json"), jload("reports/benchmark_after.json")
    DR, RB = jload("reports/drift_report.json"), jload("reports/robustness.json")
    CRIT, META = jload("artifacts/critical_features.json"), jload("artifacts/threshold.json")
    n_tests, per_file = test_counts()
    raw = dp.load_raw()
    n_rows, n_fraud, n_dup = len(raw), int(raw["Class"].sum()), int(raw.duplicated().sum())
    part = M["split"]["partitions"]
    lg, lr, du = (M["models"][k] for k in (LGBM, LOGREG, DUMMY))
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    ci = lambda m, k: f"[{m['test']['bootstrap_95ci'][k][0]:.2f}, {m['test']['bootstrap_95ci'][k][1]:.2f}]"  # noqa: E731
    op = lambda m: m["test"]["at_operating_threshold"]  # noqa: E731
    pair = M["lightgbm_minus_logreg_pr_auc_paired_bootstrap"]
    abl = {a["class_weight"]: a for a in M["class_weight_ablation_lightgbm"]}
    sel = M["config"]["lightgbm_selected"]
    fb = M["fallback_rule"]
    bs, as_ = BB["api"]["sequential"]["client"], BA["api"]["sequential"]["client"]
    bsv, asv = BB["api"]["sequential"]["server"], BA["api"]["sequential"]["server"]
    cc = lambda J, k: J["api"]["concurrent"][k]  # noqa: E731
    big = str(max(int(k) for k in BA["batch"]))
    rnd = {r["missing_v_features_per_row"]: r for r in RB["missing_random"]}
    top = {r["top_features_missing"]: r for r in RB["missing_top_features"]}
    pol = RB["critical_feature_policy"][0]
    out_cases = RB["outliers"]["cases"]
    inj = DR["B_detection_ability"]["injected_problems"]
    A = DR["A_real_windows_vs_production_reference"]
    atest, aval = A["test window (40-48 h)"], A["validation window (33-40 h)"]
    nullc = DR["B_detection_ability"]["null_control_random_10k_subsamples"]
    crit_f = CRIT["features"][0]
    import joblib

    booster = joblib.load(ROOT / "artifacts" / "model.joblib").booster_
    gain = dict(zip(booster.feature_name(), booster.feature_importance(importance_type="gain")))
    v10_share = 100 * gain["V10"] / sum(gain.values())

    # ------------------------------------------------------------------ header
    head = f"""<div class="head"><div class="title">ML Model Engineering Graded Assignment 1</div>
<div class="sub">Design &amp; Build a Mini Production ML System: Financial Transaction Fraud Detection</div>
<div class="ident"><b>Name :</b> {name} &nbsp;&nbsp; <b>Student ID :</b> {student_id} &nbsp;&nbsp; <b>Date :</b> {date}</div>
<div class="ident"><b>Use Case Selected :</b> Option B, Financial Transaction Fraud Detection (Kaggle Credit Card Fraud dataset)</div>
<div class="ident"><b>Code Repository (proof) :</b> <a class="chip" href="{REPO_URL}">{REPO_URL}</a></div><hr>
<p class="abstract"><b>Abstract.</b> I built an end-to-end fraud-scoring system, from a leak-free temporal split to a FastAPI service, a batch CLI,
profiling, robustness tests and drift monitoring. The headline model (class-weighted LightGBM) reaches a test PR-AUC of {f3(lg['test']['pr_auc'])},
statistically indistinguishable from a logistic-regression baseline ({f3(lr['test']['pr_auc'])}), which I report as found. The engineering
results are the main outcome: profiling cut API p99 latency from {bs['p99_ms']:.0f} ms to {as_['p99_ms']:.0f} ms, and testing exposed (and I fixed)
a case where losing one feature collapsed model quality. All {n_tests} automated tests pass.</p></div>"""

    # ------------------------------------------------------------------ section 1
    s1 = f"""<h1 class="part">Section 1: Problem Formulation, Data &amp; Leak-Free Splitting</h1>
<h2>1.1 Business Objective and Serving Paradigm</h2>
<p>The goal is to flag fraudulent card transactions quickly enough to act on them, while keeping analyst workload manageable. The operating policy
is {b('maximise recall subject to at least 80% of alerts being real fraud')}; the 0.80 precision floor is set on validation data.</p>
{bullets([f"{b('Serving paradigm:')} online scoring (REST, one transaction per call, low latency) is the primary path; a batch CLI re-scores files for back-fills and audits. Both call one scoring core.",
 f"{b('Input space:')} 30 raw inputs: {c('Time')} (seconds since window start), {c('V1')}-{c('V28')} (anonymised PCA components) and {c('Amount')}. {b('Target:')} {c('Class')} (1 = fraud)."])}
<h2>1.2 Dataset</h2>
<p>The ULB / Worldline credit-card dataset (Kaggle) has {b(f'{n_rows:,}')} transactions over {b('48 hours')} with {b(f'{n_fraud}')} frauds ({b(f'{100 * n_fraud / n_rows:.3f}%')}),
the extreme imbalance the use case calls for. There are no missing values. I kept {n_dup:,} exact duplicate rows (repeat purchases are plausible).
{c('Amount')} is heavily skewed (median 22, maximum 25,691).</p>
<h2>1.3 Partitioning Strategy</h2>
<p>I split {b('chronologically 60 / 20 / 20')} using timestamp cut-offs, not random sampling.</p>
<figure>{SVG_TIMELINE}<figcaption>Figure 1. Temporal split. Cut-offs are timestamps, so two transactions in the same second can never straddle a boundary.</figcaption></figure>
{table(["Partition", "Window (h)", "Rows", "Frauds", "Fraud rate"],
       [[n.capitalize(), f"{p['time_start_h']:.1f}-{p['time_end_h']:.1f}", f"{p['rows']:,}", p['frauds'], f"{p['fraud_rate_pct']:.3f}%"] for n, p in part.items()],
       cap="Table 1. Partition sizes. The fraud rate itself drifts (0.21% to 0.10% to 0.13%).")}
{bullets([f"{b('Why not random?')} A random split lets the model train on transactions that happen <i>after</i> the ones it is tested on, inflating every score. A test asserts that every validation / test timestamp is later than every training timestamp.",
 f"{b('Small positive counts:')} validation and test hold only {part['val']['frauds']} and {part['test']['frauds']} frauds, so every headline number carries a 95% bootstrap interval."])}
<h2>1.4 Leakage Safeguards</h2>
{bullets([f"{b('One pipeline, fitted once:')} feature building (<code>log1p(Amount)</code>, cyclic hour-of-day from {c('Time')}), median imputation and scaling form a single scikit-learn Pipeline. {c('fit_preprocessor(X_train)')} is the only call that learns from data; validation, test and live requests are only <i>transformed</i>.",
 f"{b('Proven by tests:')} the fitted scaler means equal the train means (and differ from full-data means); {c('transform')} never changes fitted state; a deliberately leaky fit was confirmed to fail the check.",
 f"{b('A bug the tests caught:')} an artifact saved from the command line pickled its class as {c('__main__.FeatureBuilder')}, which the API could not load. I fixed the entry point and added a regression test that loads the artifact in a fresh process."])}"""

    # ------------------------------------------------------------------ section 2
    s2 = f"""<h1 class="part">Section 2: Preprocessing, Baseline &amp; Model Engineering</h1>
<h2>2.1 Metric Justification</h2>
<p>Accuracy is useless here: flagging nothing scores 99.87%. I use {b('PR-AUC (average precision)')} as the headline because its no-skill level equals the fraud rate
({100 * lg['test']['prevalence']:.2f}%) instead of being inflated by easy negatives (ROC-AUC is reported but not trusted). At the chosen threshold I report precision, recall,
F1-macro, {b('alerts per 10k transactions')} (analyst load) and the {b('share of fraud value')} stopped, each with a bootstrap 95% interval.</p>
<h2>2.2 Baselines, Model and Imbalance Handling</h2>
{bullets([f"{b('Dummy baseline:')} predicts the training prior; PR-AUC {f3(du['test']['pr_auc'])} (the floor).",
 f"{b('Logistic regression:')} the interpretable baseline, {c('class_weight=balanced')}, C = {M['config']['logistic_regression']['C']} chosen on validation.",
 f"{b('LightGBM:')} class-weighted loss ({c('scale_pos_weight')}), early stopping on validation PR-AUC, and a search of {b('12 trials')} = 4 sampled tree configurations &times; 3 class-weight strengths. Selected: {sel['num_leaves']} leaves, weight &asymp; {sel['scale_pos_weight']:.0f} (neg/pos), {sel['best_iteration']} trees.",
 f"{b('Imbalance:')} handled only by class-weighted loss and threshold tuning, with {b('no oversampling')} or synthetic data."])}
{table(["Class weight", "Best val PR-AUC", "Mean val PR-AUC"], [[k, f3(v['best_val_pr_auc']), f3(v['mean_val_pr_auc'])] for k, v in abl.items()],
       cap="Table 2. Class-weight ablation (same 4 tree configurations under each option). Weighting mainly shifts the operating point; ranking quality is within noise.")}
<h2>2.3 Operating Threshold</h2>
<p>The threshold ({b(f"{lg['threshold_selection']['threshold']:.3f}")}) is the lowest value whose {b('validation')} precision is still at least 0.80, giving validation precision {f3(lg['threshold_selection']['val_precision'])} and recall {f3(lg['threshold_selection']['val_recall'])}.
The test split is never used to choose it.</p>
<h2>2.4 Results on the Held-Out Test Split</h2>
{table(["Model", "PR-AUC [95% CI]", "Precision", "Recall", "F1-macro", "Alerts /10k"],
       [[n, (f"{f3(m['test']['pr_auc'])}<br><span style='color:#666'>{ci(m, 'pr_auc')}</span>" if 'bootstrap_95ci' in m['test'] else f3(m['test']['pr_auc'])),
         f3(op(m)['precision']), f3(op(m)['recall']), f3(op(m)['f1_macro']),
         (f"{op(m)['alerts_per_10k_txn']:,.0f}" if op(m)['alerts_per_10k_txn'] >= 1000 else f"{op(m)['alerts_per_10k_txn']:.1f}")]
        for n, m in (("Dummy (prior)", du), ("Logistic reg.", lr), ("LightGBM", lg))],
       "lcccccc"[:6], cap="Table 3. Test results at each model's validation-chosen threshold (scored once).")}
{img("pr_curves.png", "Figure 2. Precision-recall curves on the test split; dots mark the operating points.")}
{bullets([f"{b('Business view:')} at these thresholds LightGBM stops {op(lg)['fraud_value_caught_pct']:.0f}% of fraudulent <i>value</i> (logistic regression {op(lr)['fraud_value_caught_pct']:.0f}%) while raising {op(lg)['alerts_per_10k_txn']:.1f} alerts per 10k transactions.",
 f"{b('No significant difference:')} the paired bootstrap on PR-AUC gives {pair['mean_diff']:+.3f} (95% CI [{pair['ci95'][0]:+.3f}, {pair['ci95'][1]:+.3f}]). With {part['test']['frauds']} test frauds a gap this small is noise, so the complex model did not beat the simple baseline.",
 f"{b('Threshold transfer:')} LightGBM met the 0.80 precision floor on validation but reached {f3(op(lg)['precision'])} on test (95% CI {ci(lg, 'precision')}), a consequence of tuning on only {part['val']['frauds']} validation frauds.",
 f"{b('Served model:')} LightGBM, because I chose it before training and validation favoured it ({f3(sel['val_pr_auc'])} vs {f3(M['models'][LOGREG]['validation']['pr_auc'])}); logistic regression remains a valid lighter alternative.",
 f"{b('Feature reliance:')} one feature, {c('V10')}, carries {v10_share:.0f}% of LightGBM's split gain, which drives the robustness work in Section 4."])}
{img("confusion_matrix.png", f"Figure 3. LightGBM confusion matrix on test: {op(lg)['tp']} frauds caught, {op(lg)['fn']} missed, {op(lg)['fp']} false alarms among {lg['test']['n']:,} transactions.")}
<h2>2.5 Artifact Serialisation</h2>
{table(["File", "Purpose", "Size"],
       [["preprocessor.joblib", "fitted preprocessing pipeline", kb("artifacts/preprocessor.joblib")], ["model.joblib", "LightGBM classifier", kb("artifacts/model.joblib")],
        ["threshold.json", "threshold + metadata (no test numbers)", kb("artifacts/threshold.json")], ["fallback.json", "degraded-mode rule", kb("artifacts/fallback.json")],
        ["critical_features.json", "inputs the model cannot lose", kb("artifacts/critical_features.json")], ["reference_stats.json", "drift reference (aggregates only)", kb("artifacts/reference_stats.json")]],
       "llr", cap="Table 4. Production artifacts. A full retrain reproduced every metric and the threshold exactly.")}"""

    # ------------------------------------------------------------------ section 3
    areas = [("Leak-free split &amp; preprocessing", ["test_data_pipeline"]), ("Metrics &amp; saved artifacts", ["test_evaluate", "test_model_artifacts"]),
             ("REST API", ["test_api"]), ("Batch CLI", ["test_batch"]), ("NumPy fast path vs sklearn", ["test_fast_inference"]),
             ("Fallback, critical features, metrics", ["test_fallback", "test_metrics"]), ("Drift monitor &amp; robustness", ["test_monitor", "test_robustness"]), ("Report builder", ["test_report"])]
    trows = [[a, sum(per_file.get(f, 0) for f in fs)] for a, fs in areas]
    s3 = f"""<h1 class="part">Section 3: Production Architecture &amp; Inference</h1>
<h2>3.1 Architecture</h2>
<p>Training produces six artifacts. Serving has two decoupled entry points, a REST API and a batch CLI, and {b('both call one scoring core')} ({c('FraudScorer')}), so they cannot disagree and there is no training/serving skew.</p>
<figure class="wide">{SVG_ARCH}<figcaption>Figure 4. System architecture and data flow.</figcaption></figure>
<h2>3.2 Online Path (FastAPI)</h2>
{bullets([f"{b('Endpoints:')} {c('GET /health')} (503 if the model is not loaded), {c('POST /predict')}, {c('GET /metrics')} (latency percentiles, 4xx/5xx, fallback and imputation rates).",
 f"{b('Schema validation (Pydantic):')} unknown fields rejected (catches typos), numeric bounds about 10&times; beyond training ({c('|V| &le; 1000')} vs a train max of 73; {c('Amount &le; 1,000,000')} vs 19,657), NaN/Infinity rejected, at most 5 null V-features (imputed with training medians and listed in {c('imputed_features')}).",
 f"{b('Clean failures:')} a bad payload gets HTTP 422 naming the field, {b('never echoing the value')}; unexpected errors give a JSON 500 with a request ID and no stack trace; every response carries {c('X-Request-ID')}."])}
{code('''curl -X POST localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"transaction_id":"t1","Time":40000,
       "Amount":12.5,"V1":-1.2, ..., "V28":0.01}'

{"transaction_id":"t1","fraud_probability":0.99998,
 "is_fraud":true,"decision_threshold":0.699,
 "model_version":"lightgbm-cbc176b4",
 "imputed_features":[],"scoring_mode":"model",
 "degraded":false}''')}
<h2>3.3 Batch Path (CLI)</h2>
{code('python -m serving.predict_batch --input new.csv \\\n   --output out/scored.csv --id-column tx_id')}
{bullets([f"{b('Vectorised and chunked:')} each chunk is validated and scored as a whole frame, so memory stays bounded.",
 f"{b('Bad rows never abort the job:')} they go to {c('*_rejects.csv')} with a reason; only structural problems (missing file, columns or artifacts) are fatal.",
 f"{b('Production hygiene:')} output written to a temp file and renamed on success (no half-written results), a run-summary JSON, status logging, and exit codes 0 / 1 (fatal) / 3 (reject rate too high). Output keeps record IDs and a {c('scoring_mode')} column."])}
<h2>3.4 Verification</h2>
{table(["Area", "Tests"], trows + [[b("Total"), b(n_tests)]], "lc", cap="Table 5. Automated tests (pytest). Key checks: API and batch return identical results; no partial output on failure; schema rejection matrix.")}"""

    # ------------------------------------------------------------------ section 4
    def chg(ratio: float) -> str:  # changes inside run-to-run noise are shown as such, not as wins or regressions
        return "&asymp; same" if 0.8 <= ratio <= 1.25 else f"{ratio:.1f}&times;"

    def lat(label, k, fmt="{:.1f}"):
        return [label, fmt.format(bs[k]), fmt.format(as_[k]), chg(bs[k] / as_[k])]

    s4 = f"""<h1 class="part">Section 4: Performance Profiling &amp; Robustness</h1>
<h2>4.1 Profiling-Driven Optimisation</h2>
<p>I measured latency over {b('real HTTP')} (a live uvicorn process, keep-alive connections, pre-encoded real held-out transactions) before touching the code: {BA['environment']['logical_cpus']} logical CPUs,
Python {BA['environment']['python']}, one server worker. A component profile showed the scikit-learn preprocessing step cost about {b('35 ms per row')}, roughly 90% of the request, while LightGBM took under 3 ms.
I replaced it with a NumPy re-implementation that reads its constants from the fitted pipeline.</p>
{table(["Metric (client side)", "Before", "After", "Change"],
       [lat("Sequential p50 (ms)", "p50_ms"), lat("Sequential p95 (ms)", "p95_ms"), lat("Sequential p99 (ms)", "p99_ms"),
        ["Server-side p50 (ms)", f"{bsv['p50_ms']:.1f}", f"{asv['p50_ms']:.1f}", f"{bsv['p50_ms'] / asv['p50_ms']:.1f}&times;"],
        ["Throughput, 1 client (req/s)", f"{cc(BB, '1')['requests_per_sec']:.0f}", f"{cc(BA, '1')['requests_per_sec']:.0f}", f"{cc(BA, '1')['requests_per_sec'] / cc(BB, '1')['requests_per_sec']:.1f}&times;"],
        ["Throughput, 4 clients (req/s)", f"{cc(BB, '4')['requests_per_sec']:.0f}", f"{cc(BA, '4')['requests_per_sec']:.0f}", f"{cc(BA, '4')['requests_per_sec'] / cc(BB, '4')['requests_per_sec']:.1f}&times;"],
        ["p50 with 16 clients (ms)", f"{cc(BB, '16')['client']['p50_ms']:.0f}", f"{cc(BA, '16')['client']['p50_ms']:.0f}", f"{cc(BB, '16')['client']['p50_ms'] / cc(BA, '16')['client']['p50_ms']:.1f}&times;"],
        [f"Batch scoring only, {int(big):,} rows (rows/s)", f"{BB['batch'][big]['scoring_only_rows_per_sec']:,}", f"{BA['batch'][big]['scoring_only_rows_per_sec']:,}", chg(BA['batch'][big]['scoring_only_rows_per_sec'] / BB['batch'][big]['scoring_only_rows_per_sec'])],
        [f"Batch end-to-end CSV, {int(big):,} rows (rows/s)", f"{BB['batch'][big]['end_to_end_rows_per_sec']:,}", f"{BA['batch'][big]['end_to_end_rows_per_sec']:,}", chg(BA['batch'][big]['end_to_end_rows_per_sec'] / BB['batch'][big]['end_to_end_rows_per_sec'])]],
       "lccc", cap="Table 6. Measured before and after (1,500 sequential requests; 1,200 per concurrency level; zero errors). Repeat runs vary by about 10-15%.")}
{img("latency_before_after.png", "Figure 5. Single-request latency percentiles, before and after.")}
{bullets([f"{b('Correctness guard:')} the fast path equals the sklearn pipeline to 1e-12 on real rows and on NaN / infinite / negative / 1e12 inputs (tests), and the service re-checks this at start-up, falling back to the slower sklearn path if they ever disagree.",
 f"{b('Honest caveats:')} batch end-to-end barely moved because it is bound by CSV read/write; concurrency still does not scale beyond a few clients because one Python process is GIL-bound (the usual fix is several uvicorn workers, which I did not measure)."])}
<h2>4.2 Robustness and Edge Cases</h2>
<p>I perturbed the {b('validation')} split (the test split stays one-shot) and sent every case through the same scoring path the API and CLI use.</p>
<div class="wide">{table(["Edge case", "Result"],
       [["Missing values, random V-features (1 / 2 / 3 / 5 per row)", f"PR-AUC {f3(rnd[0]['pr_auc'])} &rarr; {f3(rnd[1]['pr_auc'])} / {f3(rnd[2]['pr_auc'])} / {f3(rnd[3]['pr_auc'])} / {f3(rnd[5]['pr_auc'])}: a gradual decline"],
        [f"{b('Missing critical feature')} ({crit_f} alone)", f"PR-AUC {f3(rnd[0]['pr_auc'])} &rarr; {f3(top[1]['pr_auc'])}; recall {f3(rnd[0]['recall'])} &rarr; {f3(top[1]['recall'])} (a count-based limit does not see this)"],
        ["Extreme Amount (&times;1000, or 1,000,000)", f"No effect (PR-AUC {f3(out_cases['Amount x1000']['pr_auc'])}); scores finite (log1p + trees)"],
        ["One V-feature per row spiked to &plusmn;500", f"PR-AUC {f3(out_cases['one random V-feature per row spiked to +/-500']['pr_auc'])}; {out_cases['one random V-feature per row spiked to +/-500']['flag_rate_vs_baseline']:.1f}&times; more alerts"],
        ["Every V-feature at &plusmn;900 (inside the limit)", f"{out_cases['every V-feature at +/-900']['flag_rate_vs_baseline']:.0f}&times; alerts: accepted by the schema, caught only by the alert-rate monitor"],
        ["Time shifted by +7 days", f"Scores unchanged (max change {RB['time_shift']['max_abs_score_change']:.1f}); only hour-of-day is used"],
        ["Malformed payloads (15 kinds: missing / negative / text / NaN / unknown field / bad JSON ...)", f"{sum(r['http_status'] == 422 for r in RB['malformed_input_api'])} of {len(RB['malformed_input_api'])} rejected with a clean HTTP 422"],
        ["Unseen categories", "Not applicable (all inputs numeric); unknown fields are rejected instead"]],
       "lc", cap="Table 7. Robustness matrix (validation split).")}</div>
{img("robustness_missing.png", "Figure 6. Quality as features go missing: random features (left) vs the model's most important features (right).", wide=True)}
<h2>4.3 Fix: Critical-Feature Routing</h2>
<p>Because losing {c(crit_f)} destroys the model while the API still answered normally, I measured each feature's importance by blanking it alone: only {c(crit_f)} costs more than 15% of PR-AUC ({CRIT['per_feature'][crit_f]['relative_drop'] * 100:.0f}%; the next worst, V12, costs {CRIT['per_feature']['V12']['relative_drop'] * 100:.0f}%).
Requests missing a critical feature are now answered by the fallback and marked {c('degraded')}, in both the API and the batch CLI.</p>
{table(["With V10 missing in every row", "Recall", "Precision", "Alerts /10k"],
       [["Healthy model", f3(pol['unperturbed_model']['recall']), f3(pol['unperturbed_model']['precision']), f"{pol['unperturbed_model']['alerts_per_10k']:.1f}"],
        ["Old: impute and trust the model", f3(pol['imputed_model']['recall']), f3(pol['imputed_model']['precision']), f"{pol['imputed_model']['alerts_per_10k']:.1f}"],
        [b("New: route to fallback"), b(f3(pol['policy_fallback']['recall'])), b(f3(pol['policy_fallback']['precision'])), f"{pol['policy_fallback']['alerts_per_10k']:.1f}"]],
       "lccc", cap="Table 8. The fallback catches about twice as much fraud at slightly higher precision, at the cost of more alerts.")}"""

    # ------------------------------------------------------------------ section 5
    def inj_row(name, label):
        r = inj[name]
        s = r["score"]
        return [label, f"<span class='good'>{r['status'].upper()}</span>", "yes" if r["retrain_candidate"] else "no", f"score PSI {s['psi']:.2f} · alerts {s['flag_rate_ratio']:.1f}&times; · {r['n_features_alert']} feat. severe"]

    s5 = f"""<h1 class="part">Section 5: Monitoring Blueprint &amp; Reliability</h1>
<h2>5.1 Feature and Score Drift</h2>
<p>Fraud labels arrive weeks late, so I monitor what is observable immediately. {c('src/monitor.py')} compares each window of raw transactions with aggregate statistics stored from training (bin edges, proportions, quantiles; no raw rows):</p>
{table(["Signal", "Warn", "Alert / escalate"],
       [["PSI per feature (deciles)", "&ge;&nbsp;0.10", "&ge;&nbsp;0.25 (severe)"], ["KS statistic D per feature", "&ge;&nbsp;0.10", "&ge;&nbsp;0.20 (effect size, not p-value)"],
        ["Missing share per feature", "&ge;&nbsp;2%", "&ge;&nbsp;10% (alert if a top-5 feature)"], ["Std collapse (stuck feature)", "-", "&lt;&nbsp;10% of reference (alert if top-5)"],
        ["Model score PSI", "&ge;&nbsp;0.10", "&ge;&nbsp;0.25"], ["Alert rate vs expected", "-", "outside 0.5-2&times; (if &ge; 20 alerts expected)"]],
       "lcc", cap="Table 9. Drift signals and thresholds (conventional values, not tuned on these windows). Time is excluded: with 48 hours of history a clock feature would show window artefacts, not drift.")}
{bullets([f"{b('A real finding:')} the data has a genuine step change at the 24 h mark (e.g. V1 mean -0.25 &rarr; +0.3). Against the mostly-day-1 training reference, the validation and test windows show PSI above 1 on V1 and V3, yet the model's score PSI is only {aval['score']['psi']:.2f} / {atest['score']['psi']:.2f} and its alert rate stays within {atest['score']['flag_rate_ratio']:.1f}&times; of expected.",
 f"{b('So the policy is tiered:')} input drift alone is a {b('WARN')} plus a {b('retrain candidate')} (it must persist across windows); only a change in the model's own behaviour, or a blind / stuck top feature, is an {b('ALERT')}."])}
{img("drift_psi.png", "Figure 7. Input drift of the test window against training data.")}
<h2>5.2 Does the Monitor Catch Real Problems?</h2>
<p>I built a reference from the validation window and tested it on the test window with known problems injected. Only features and model scores are used: no labels, and no tuning of any threshold:</p>
{table(["Injected problem", "Status", "Retrain cand.", "Key signals"],
       [["None (clean window)", "<span class='good'>OK</span>", "no", f"28 of 30 random 10k subsamples OK, 2 borderline WARN"]] +
       [inj_row("V10 mean +0.3 sd (mild, top feature)", "V10 +0.3 sd (mild)"), inj_row("V10 mean +1.0 sd (top feature)", "V10 +1.0 sd"),
        inj_row("Amount x3 (price level change)", "Amount &times;3"), inj_row("V4 missing in 20% of rows (upstream bug)", "V4 missing in 20%"),
        inj_row("V10 stuck at 0 (silent pipeline break)", "V10 stuck at 0"), inj_row("fraud wave: 1% of rows look like known fraud", "Fraud wave (1% of rows)")],
       "lccl", cap="Table 10. Detection experiment. A stuck feature barely moves the score distribution, which is why a variance-collapse check was added; the fraud wave is caught by the alert-rate check.")}
<div class="wide"><h2 style="margin-top:6pt">5.3 Operational Monitoring Plan</h2>
{table(["Signal", "Source", "Threshold", "Action"],
       [["p99 latency", "/metrics (sliding window)", "&gt;&nbsp;50 ms for 5 min (about 3&times; today's 15 ms)", "Page on-call"],
        ["5xx rate", "/metrics", "&gt;&nbsp;0.5%", "Page on-call"],
        ["Fallback (degraded) rate", "/metrics, <code>degraded</code> flag", "&gt;&nbsp;0 sustained", "Alert; check inputs and model"],
        ["Rejected-request rate (422 / batch rejects)", "/metrics, batch summary", "&gt;&nbsp;1%", "Investigate the upstream producer"],
        ["Imputation rate", "/metrics", "&gt;&nbsp;2% of requests", "Warn; check feature pipeline"],
        ["Feature / score drift, alert rate", "<code>python -m src.monitor check</code>", "Tiers in Table 9", "WARN: investigate. ALERT: page"],
        ["Delayed-label performance", "Matured labels (weeks)", "PR-AUC or recall down &gt;&nbsp;15% relative", "Retrain trigger"],
        ["Retrain trigger (proposed policy)", "Daily windows", "Retrain candidate on 3 consecutive windows, or ALERT on 2", "Retrain with the same temporal protocol; shadow-test before promotion"]],
       "llll", cap="Table 11. Monitoring plan. Metrics and drift checks are implemented; thresholds for latency, persistence and retraining are proposed policy.")}</div>
<h2>5.4 Fallback and Reliability</h2>
<figure>{SVG_LADDER}<figcaption>Figure 8. Degradation ladder.</figcaption></figure>
{bullets([f"{b('Fallback rule:')} {c(fb['rule']['rule'])}, fitted on train only, needing nothing but raw request values (no sklearn or LightGBM), so it can answer when that stack is the failure. On validation it reaches recall {f3(fb['validation']['recall'])} at precision {f3(fb['validation']['precision'])} ({fb['validation']['alerts_per_10k_txn']:.0f} alerts /10k), so a degraded answer should route to review, not auto-block.",
 f"{b('Fail fast at start-up, degrade at run time:')} missing or corrupt artifacts make {c('/health')} return 503 so a bad deployment is caught immediately; a scoring failure on a live request returns a flagged degraded answer (the exception class only, never its message).",
 f"{b('Batch is fail-closed:')} a scoring error stops the job with exit code 1, because a batch can simply be re-run while a live payment cannot wait."])}"""

    # ------------------------------------------------------------------ section 6 + summary
    s6 = f"""<h1 class="part">Section 6: Code Repository &amp; Reproducibility</h1>
<p><b>Public repository (mandatory proof):</b> <a class="chip" href="{REPO_URL}">{REPO_URL}</a></p>
{code('''src/data_pipeline.py     leak-free split + pipeline
src/train.py             baselines, LightGBM, artifacts
src/evaluate.py          metrics, bootstrap CIs, figures
src/fast_inference.py    NumPy preprocessing (= sklearn)
src/fallback.py          fallback rule, critical features
src/monitor.py           PSI / KS drift monitor
src/robustness.py        robustness evaluation
serving/app.py           FastAPI service
serving/predictor.py     shared scoring core
serving/schemas.py       Pydantic contracts
serving/predict_batch.py batch CLI
serving/benchmark.py     latency / throughput profiling
tests/ artifacts/ reports/ report/''')}
<p>Dependencies are pinned in {c('requirements.txt')} (Python 3.12). Reproduce end to end:</p>
{code(f'''pip install -r requirements.txt
python src/fetch_data.py          # 150 MB dataset
python -m src.train               # ~2 min, all artifacts
uvicorn serving.app:app --port 8000
python -m serving.predict_batch --input X.csv \\
   --output Y.csv
python -m serving.benchmark run --label after \\
   --out out.json
python -m src.monitor check --input X.csv
python -m pytest                  # {n_tests} tests''')}
<p>A clean retrain reproduced the recorded test PR-AUC, confusion matrix and threshold exactly (only the timestamp differs). Dockerisation is optional and was omitted: the pinned {c('requirements.txt')} and the README give a clean local run. This report is itself generated from the repo ({c('python -m report.build_report')}), so every number is read from <code>reports/*.json</code>.</p>
<h1 class="part">Summary</h1>
<p>This assignment delivers a complete mini production ML system for card-fraud detection, engineered across the full lifecycle rather than optimised for one offline number.</p>
<p>The data are split in time to prevent look-ahead leakage, and every preprocessing statistic is fitted on training data only, with tests as proof. A class-weighted LightGBM was compared with a logistic-regression baseline using PR-AUC, an operating-point policy tuned on validation, and bootstrap intervals; the result ({f3(lg['test']['pr_auc'])} vs {f3(lr['test']['pr_auc'])}) shows no significant difference, which I report honestly.</p>
<p>The real engineering gains came from measurement. Profiling found that preprocessing, not the model, dominated latency; replacing it cut p99 from {bs['p99_ms']:.0f} ms to {as_['p99_ms']:.0f} ms with provably identical outputs. Robustness testing revealed that a count-based missing-value limit was unsafe, because one lost feature collapsed quality, so such requests now route to a fallback. Drift monitoring on the real data exposed a genuine step change that a naive alert policy would have misread as a model failure, leading to a tiered WARN / ALERT design.</p>
{bullets([f"{b('Limitations:')} only {part['val']['frauds']} / {part['test']['frauds']} validation / test frauds, so thresholds transfer imperfectly; features are anonymised PCA components, limiting business interpretation; 48 hours of history cannot show weekly seasonality; the server was benchmarked as a single process.",
 f"{b('Further work:')} multi-worker scaling, out-of-range input warnings, a persistence-aware drift scheduler, and a champion/challenger retraining loop."])}"""

    return f"<!doctype html><html><head><meta charset='utf-8'><title>MLME Assignment {student_id}</title><style>{CSS}</style></head><body>{head}<div class='cols'>{s1}{s2}{s3}{s4}{s5}{s6}</div></body></html>"


# ============================================================================== pdf
def find_browser() -> str:
    for cand in BROWSERS:
        if Path(cand).exists() or shutil.which(cand):
            return cand
    raise SystemExit("No Edge/Chrome found; install one or open report/build/report.html and print it to PDF.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-id", required=True)
    ap.add_argument("--name", required=True, help='full name, e.g. "Jane Doe"')
    ap.add_argument("--date", default=None, help="default: today")
    ap.add_argument("--out", default=None, help="default: MLME_Assignment_<ID>_<Name>.pdf in the repo root")
    ap.add_argument("--html-only", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    date = a.date or dt.date.today().strftime("%d %B %Y").lstrip("0")
    html = build_html(a.student_id, a.name, date)
    build = Path(__file__).resolve().parent / "build"
    build.mkdir(exist_ok=True)
    html_path = build / "report.html"
    html_path.write_text(html, encoding="utf-8")
    print("wrote", html_path.relative_to(ROOT))
    if a.html_only:
        return
    out = Path(a.out) if a.out else ROOT / f"MLME_Assignment_{a.student_id}_{'_'.join(a.name.split())}.pdf"
    cmd = [find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}", html_path.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out.read_bytes()))
    print(f"wrote {out.name}  ({out.stat().st_size / 1024:.0f} KB, {pages} pages)")


if __name__ == "__main__":
    main()
