"""Batch path: score a CSV of unseen transactions and write predictions keyed by record ID.

    python -m serving.predict_batch --input new_transactions.csv --output out/scored.csv

Input : CSV with columns Time, V1..V28, Amount (extra columns such as Class are ignored).
Output: <output>                 record_id, fraud_probability, is_fraud, n_imputed, scoring_mode
        <output stem>_rejects.csv  record_id, reason   (rows that could not be scored)
        <output stem>.summary.json run metadata: counts, threshold, model version, throughput

Behaviour
* Vectorised: each chunk is validated and scored as a whole frame (no per-row Python loop).
* Chunked: memory stays bounded for files larger than RAM.
* Rows missing a CRITICAL feature (see artifacts/critical_features.json) are answered by the fallback
  rule and marked in `scoring_mode`, because the model is unreliable without them.
* Bad rows never abort the job: they go to the rejects file with a reason. Only structural
  problems (missing file / columns / artifacts) are fatal.
* The output is written to a temp file and renamed on success, so a crash never leaves a
  half-written result that looks complete.
* record_id = value of --id-column if given, else the 0-based data-row number in the input.

Exit codes: 0 success | 1 fatal error | 3 finished, but reject rate exceeded --max-reject-rate.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from serving.predictor import ArtifactError, FraudScorer, SchemaError, validate_frame
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES, V_COLS

log = logging.getLogger("predict_batch")

EXIT_OK, EXIT_FATAL, EXIT_HIGH_REJECT_RATE = 0, 1, 3


def run_batch(
    input_path: Path | str,
    output_path: Path | str,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    id_column: str | None = None,
    chunk_size: int = 100_000,
) -> dict:
    """Score `input_path` into `output_path`; returns the run summary (also written to disk)."""
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejects_path = output_path.with_name(f"{output_path.stem}_rejects.csv")
    summary_path = output_path.with_name(f"{output_path.stem}.summary.json")
    tmp_out, tmp_rej = (p.with_name(p.name + ".tmp") for p in (output_path, rejects_path))

    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    scorer = FraudScorer(artifacts_dir, n_jobs=None)  # None -> LightGBM uses all cores for big chunks
    log.info("START input=%s output=%s model=%s threshold=%.4f chunk_size=%d", input_path, output_path,
             scorer.model_version, scorer.threshold, chunk_size)

    n_in = n_scored = n_rejected = n_flagged = n_fallback = 0
    first = True
    try:
        dtype = {id_column: str} if id_column else None
        for chunk in pd.read_csv(input_path, chunksize=chunk_size, dtype=dtype):
            if id_column and id_column not in chunk.columns:
                raise SchemaError(f"id column '{id_column}' not found in input")
            record_id = chunk[id_column] if id_column else pd.Series(chunk.index, index=chunk.index)

            numeric, reason = validate_frame(chunk)  # raises SchemaError if required columns are absent
            ok = reason.isna()
            valid = numeric.loc[ok, RAW_FEATURES]
            # score_safe: model for normal rows; fallback for rows missing a critical feature (0-row input is fine)
            proba, flagged, mode = (scorer.score_safe(valid.to_numpy(dtype=float)) if ok.any()
                                    else (np.empty(0), np.empty(0, dtype=bool), np.empty(0, dtype=object)))
            out = pd.DataFrame({
                "record_id": record_id[ok].to_numpy(),
                "fraud_probability": proba,
                "is_fraud": flagged,
                "n_imputed": valid[V_COLS].isna().sum(axis=1).to_numpy(),
                "scoring_mode": mode,
            }, index=valid.index)
            rej = pd.DataFrame({"record_id": record_id[~ok], "reason": reason[~ok]})

            mode, header = ("w", True) if first else ("a", False)
            out.to_csv(tmp_out, mode=mode, header=header, index=False)
            rej.to_csv(tmp_rej, mode=mode, header=header, index=False)
            first = False

            n_in += len(chunk)
            n_scored += len(out)
            n_rejected += len(rej)
            n_flagged += int(out["is_fraud"].sum())
            n_fallback += int((out["scoring_mode"] != "model").sum())
            log.debug("chunk done: rows_in=%d scored=%d rejected=%d", len(chunk), len(out), len(rej))

        if first:  # header-only input: still produce well-formed (empty) outputs
            pd.DataFrame(columns=["record_id", "fraud_probability", "is_fraud", "n_imputed", "scoring_mode"]).to_csv(tmp_out, index=False)
            pd.DataFrame(columns=["record_id", "reason"]).to_csv(tmp_rej, index=False)
        os.replace(tmp_out, output_path)  # atomic publish
        os.replace(tmp_rej, rejects_path)
    except BaseException:
        for p in (tmp_out, tmp_rej):
            p.unlink(missing_ok=True)
        raise

    seconds = time.perf_counter() - t0
    summary = {
        "input": str(input_path), "output": str(output_path), "rejects": str(rejects_path),
        "rows_in": n_in, "rows_scored": n_scored, "rows_rejected": n_rejected,
        "reject_rate": n_rejected / n_in if n_in else 0.0,
        "rows_flagged_fraud": n_flagged, "flag_rate": n_flagged / n_scored if n_scored else 0.0,
        "rows_scored_by_fallback": n_fallback, "fallback_rate": n_fallback / n_scored if n_scored else 0.0,
        "critical_features": scorer.critical_features,
        "decision_threshold": scorer.threshold, "model_version": scorer.model_version,
        "started_at_utc": started_at.isoformat(timespec="seconds"),
        "seconds": round(seconds, 3),
        "throughput_rows_per_sec": round(n_in / seconds, 1) if seconds > 0 else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("DONE rows_in=%d scored=%d rejected=%d flagged=%d fallback=%d in %.2fs (%.0f rows/s)", n_in, n_scored,
             n_rejected, n_flagged, n_fallback, seconds, summary["throughput_rows_per_sec"] or 0)
    if n_fallback:
        log.warning("%d row(s) answered by the fallback (missing critical feature %s) - see scoring_mode column",
                    n_fallback, scorer.critical_features)
    if n_rejected:
        log.warning("%d row(s) rejected - see %s", n_rejected, rejects_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Batch fraud scoring.")
    ap.add_argument("--input", required=True, help="CSV of transactions to score")
    ap.add_argument("--output", required=True, help="CSV to write predictions to")
    ap.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    ap.add_argument("--id-column", default=None, help="input column to use as record_id (default: row number)")
    ap.add_argument("--chunk-size", type=int, default=100_000)
    ap.add_argument("--max-reject-rate", type=float, default=0.10,
                    help="exit with code 3 if more than this share of rows is rejected (default 0.10)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    try:
        summary = run_batch(args.input, args.output, args.artifacts_dir, args.id_column, args.chunk_size)
    except (FileNotFoundError, SchemaError, ArtifactError, ValueError, pd.errors.EmptyDataError) as exc:
        log.error("FAILED: %s", exc)
        return EXIT_FATAL
    except Exception:
        log.exception("FAILED with unexpected error")
        return EXIT_FATAL
    if summary["reject_rate"] > args.max_reject_rate:
        log.error("reject rate %.1f%% exceeds limit %.1f%%", 100 * summary["reject_rate"], 100 * args.max_reject_rate)
        return EXIT_HIGH_REJECT_RATE
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
