"""Shared fixtures: a small synthetic dataset with the same schema as creditcard.csv."""
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import V_COLS


@pytest.fixture()
def raw_df() -> pd.DataFrame:
    """2,000 chronological rows. Feature means DRIFT over time on purpose, so statistics fitted
    on the train slice differ from statistics on the full data - this makes leakage detectable."""
    rng = np.random.default_rng(0)
    n = 2000
    t = np.sort(rng.integers(0, 172_800, size=n)).astype("float64")  # 48h, with some tied timestamps
    drift = (t / t.max())[:, None]  # 0 -> 1 across the window
    data = rng.normal(0, 1, size=(n, len(V_COLS))) + 3 * drift
    df = pd.DataFrame(data, columns=V_COLS)
    df.insert(0, "Time", t)
    df["Amount"] = rng.lognormal(3, 1.2, size=n).round(2)
    df["Class"] = (rng.random(n) < 0.03).astype(int)
    return df
