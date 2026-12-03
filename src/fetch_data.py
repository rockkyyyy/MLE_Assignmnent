"""Download the credit-card fraud dataset into data/raw/ (idempotent).

The dataset (ULB Machine Learning Group / Worldline, 2013) is the one hosted on Kaggle
("Credit Card Fraud Detection"). Kaggle needs a login, so we fetch the identical public
mirror used by the TensorFlow imbalanced-data tutorial.

Usage:  python src/fetch_data.py
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "creditcard.csv"
EXPECTED_BYTES = 150_828_752  # sanity check against truncated downloads

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fetch_data")


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size == EXPECTED_BYTES:
        log.info("Dataset already present at %s - nothing to do.", DEST)
        return
    log.info("Downloading %s -> %s", URL, DEST)
    urllib.request.urlretrieve(URL, DEST)
    size = DEST.stat().st_size
    if size != EXPECTED_BYTES:
        raise RuntimeError(f"Unexpected file size {size} (expected {EXPECTED_BYTES}); download may be corrupt.")
    log.info("Done (%.1f MB).", size / 1e6)


if __name__ == "__main__":
    main()
