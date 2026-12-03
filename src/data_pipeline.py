"""Phase 1 - ingestion, strict temporal splitting, and the leak-free preprocessing pipeline.

Design rules enforced here
--------------------------
1. Split by TIME (never random): train < validation < test, with strict timestamp cutoffs.
2. Every learned preprocessing statistic (imputer medians, scaler mean/std/IQR) is fitted on
   the TRAIN partition only. Validation, test and live requests are only ever *transformed*.
3. The whole preprocessing chain is one sklearn Pipeline object, serialised as a single
   artifact, so training and serving cannot drift apart.

CLI (from the repo root):
    python -m src.data_pipeline
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
SPLIT_REPORT_PATH = REPORTS_DIR / "split_report.json"

TARGET = "Class"
V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *V_COLS, "Amount"]  # the contract with the outside world (API / batch files)
MODEL_FEATURES = [*V_COLS, "log_amount", "hour_sin", "hour_cos"]  # what the model actually sees

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- ingestion
def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV and validate it has the expected schema and a binary target."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python src/fetch_data.py` first.")
    df = pd.read_csv(path)
    missing = [c for c in [*RAW_FEATURES, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"Target column '{TARGET}' must be binary 0/1.")
    shown = Path(path).resolve().relative_to(ROOT).as_posix() if Path(path).resolve().is_relative_to(ROOT) else Path(path).name
    log.info("Loaded %s rows x %s columns from %s", f"{len(df):,}", df.shape[1], shown)  # no absolute paths in logs
    return df


# --------------------------------------------------------------------------- splitting
@dataclass(frozen=True)
class TemporalSplit:
    """Train / validation / test partitions plus the timestamp cutoffs that define them."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: float  # train has Time <  train_end ; validation has train_end <= Time < val_end
    val_end: float  # test has Time >= val_end


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> TemporalSplit:
    """Split chronologically using *timestamp* cutoffs.

    Cutoffs are timestamps (not row positions), so two transactions sharing the same second can
    never straddle a boundary. The original row index is preserved and doubles as a record ID.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("Need 0 < train_frac, val_frac and train_frac + val_frac < 1.")
    df = df.sort_values("Time", kind="stable")  # defends against unsorted input files
    n = len(df)
    train_end = float(df["Time"].iloc[int(n * train_frac)])
    val_end = float(df["Time"].iloc[int(n * (train_frac + val_frac))])
    t = df["Time"]
    return TemporalSplit(
        train=df[t < train_end],
        val=df[(t >= train_end) & (t < val_end)],
        test=df[t >= val_end],
        train_end=train_end,
        val_end=val_end,
    )


def split_xy(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate raw model inputs from the label."""
    return part[RAW_FEATURES], part[TARGET]


def split_report(split: TemporalSplit) -> dict:
    """Per-partition size, fraud count/rate and time span (hours) - evidence for the report."""
    rep: dict = {"train_end_sec": split.train_end, "val_end_sec": split.val_end, "partitions": {}}
    for name in ("train", "val", "test"):
        part = getattr(split, name)
        rep["partitions"][name] = {
            "rows": int(len(part)),
            "frauds": int(part[TARGET].sum()),
            "fraud_rate_pct": round(100 * float(part[TARGET].mean()), 4),
            "time_start_h": round(float(part["Time"].min()) / 3600, 2),
            "time_end_h": round(float(part["Time"].max()) / 3600, 2),
        }
    return rep


# --------------------------------------------------------------------------- preprocessing
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless raw -> model-ready feature mapping (learns nothing, so it cannot leak).

    * log_amount : log1p of Amount (negatives clipped to 0) tames the heavy right tail and
                   neutralises extreme outliers such as 25,691 or 1e12.
    * hour_sin/cos: cyclical hour-of-day from `Time` (seconds since first transaction).
    * +/-inf     : turned into NaN so the downstream imputer handles them like missing values.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")
        out = X[V_COLS].astype("float64").copy()
        out["log_amount"] = np.log1p(X["Amount"].astype("float64").clip(lower=0))
        hour = (X["Time"].astype("float64") // 3600) % 24
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        return out.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_FEATURES)


def build_preprocessor() -> Pipeline:
    """Return an UNFITTED preprocessing pipeline: feature building -> impute -> scale.

    Imputer medians and scaler statistics are learned when `.fit()` is called - and the only
    place that happens is `fit_preprocessor()` below, on the training partition.
    """

    def numeric(scaler):
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler)])

    columns = ColumnTransformer(
        [
            ("v", numeric(StandardScaler()), V_COLS),
            ("amount", numeric(RobustScaler()), ["log_amount"]),
            ("hour", SimpleImputer(strategy="median"), ["hour_sin", "hour_cos"]),
        ],
        verbose_feature_names_out=False,
    )
    pipe = Pipeline([("features", FeatureBuilder()), ("columns", columns)])
    pipe.set_output(transform="pandas")
    return pipe


def fit_preprocessor(X_train: pd.DataFrame) -> Pipeline:
    """Fit on TRAIN only. This is the single call that learns anything from data."""
    pre = build_preprocessor()
    pre.fit(X_train)
    return pre


# --------------------------------------------------------------------------- CLI
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    split = temporal_split(load_raw())
    report = split_report(split)
    for name, stats in report["partitions"].items():
        log.info("%-5s rows=%-7s frauds=%-4s fraud_rate=%.4f%%  time=%.1fh..%.1fh", name, f"{stats['rows']:,}",
                 stats["frauds"], stats["fraud_rate_pct"], stats["time_start_h"], stats["time_end_h"])

    X_train, _ = split_xy(split.train)
    pre = fit_preprocessor(X_train)  # <- fitted on train only
    for name in ("val", "test"):  # <- transform only
        Xt = pre.transform(split_xy(getattr(split, name))[0])
        assert list(Xt.columns) == MODEL_FEATURES and not Xt.isna().any().any()
        log.info("%s transformed -> shape %s, no NaNs", name, Xt.shape)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pre, PREPROCESSOR_PATH)
    SPLIT_REPORT_PATH.write_text(json.dumps(report, indent=2))
    log.info("Saved %s and %s", PREPROCESSOR_PATH.relative_to(ROOT), SPLIT_REPORT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    # When run as a script/-m, this file is the module `__main__`, and joblib would pickle our
    # classes as `__main__.FeatureBuilder` - unloadable from the API. Re-importing under the real
    # name makes artifacts reference `src.data_pipeline.FeatureBuilder` instead.
    from src.data_pipeline import main as _main

    _main()
