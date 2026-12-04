"""Phase 3 tests for the batch path: vectorised scoring, record IDs, bad-row handling, exit codes."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from serving import predict_batch
from serving.predict_batch import EXIT_FATAL, EXIT_HIGH_REJECT_RATE, EXIT_OK, main, run_batch
from serving.predictor import FraudScorer
from src.data_pipeline import ARTIFACTS_DIR, RAW_FEATURES


@pytest.fixture()
def csv_in(tmp_path, real_sample):
    df = real_sample.reset_index(drop=True).copy()
    df.insert(0, "tx_id", [f"T{i:04d}" for i in range(len(df))])
    path = tmp_path / "in.csv"
    df.to_csv(path, index=False)
    return path, df


def cli(*args) -> int:
    return main([*map(str, args)])


# ----------------------------------------------------------------------------- core behaviour
def test_scores_every_row_and_matches_direct_scoring(tmp_path, csv_in):
    path, df = csv_in
    out = tmp_path / "out" / "scored.csv"
    s = run_batch(path, out)
    res = pd.read_csv(out)
    assert list(res.columns) == ["record_id", "fraud_probability", "is_fraud", "n_imputed", "scoring_mode"]
    assert len(res) == len(df) == s["rows_scored"] and s["rows_rejected"] == 0
    assert res["record_id"].tolist() == list(range(len(df)))  # default id = 0-based row number
    expected = FraudScorer(ARTIFACTS_DIR).predict_proba(df[RAW_FEATURES])
    np.testing.assert_allclose(res["fraud_probability"], expected, rtol=0, atol=1e-9)  # CSV round-trip precision
    assert res["is_fraud"].tolist() == (expected >= s["decision_threshold"]).tolist()
    assert set(res["scoring_mode"]) == {"model"} and s["rows_scored_by_fallback"] == 0  # complete rows -> model


def test_id_column_is_used_as_record_id(tmp_path, csv_in):
    path, df = csv_in
    run_batch(path, tmp_path / "o.csv", id_column="tx_id")
    assert pd.read_csv(tmp_path / "o.csv")["record_id"].tolist() == df["tx_id"].tolist()


def test_unknown_id_column_is_fatal(tmp_path, csv_in):
    assert cli("--input", csv_in[0], "--output", tmp_path / "o.csv", "--id-column", "nope") == EXIT_FATAL
    assert not (tmp_path / "o.csv").exists()


def test_chunk_size_does_not_change_results(tmp_path, csv_in):
    path, _ = csv_in
    run_batch(path, tmp_path / "big.csv", chunk_size=10_000)
    run_batch(path, tmp_path / "small.csv", chunk_size=7)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "big.csv"), pd.read_csv(tmp_path / "small.csv"))


def test_extra_columns_are_ignored(tmp_path, csv_in):
    path, df = csv_in  # input already carries tx_id and Class, which are not model inputs
    assert run_batch(path, tmp_path / "o.csv")["rows_scored"] == len(df)


def test_summary_file_records_run_metadata(tmp_path, csv_in):
    s = run_batch(csv_in[0], tmp_path / "o.csv")
    on_disk = json.loads((tmp_path / "o.summary.json").read_text())
    assert on_disk == s
    assert s["rows_in"] == 100 and s["throughput_rows_per_sec"] > 0 and s["model_version"].startswith("lightgbm-")


# ----------------------------------------------------------------------------- bad rows
def test_bad_rows_are_rejected_with_reasons_but_do_not_abort(tmp_path, csv_in):
    _, df = csv_in
    bad = df.head(8).copy().astype({"Amount": object, "Time": object})
    bad.loc[0, "Amount"] = "abc"  # non-numeric
    bad.loc[1, "Amount"] = -10  # out of range
    bad.loc[2, "Time"] = np.nan  # mandatory field missing
    bad.loc[3, [f"V{i}" for i in range(1, 8)]] = np.nan  # 7 missing V-features (> limit)
    bad.loc[4, "Amount"] = "inf"  # non-finite
    bad.loc[5, "V3"] = np.nan  # fine: a single missing V is imputed
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)

    s = run_batch(path, tmp_path / "o.csv", id_column="tx_id")
    rej = pd.read_csv(tmp_path / "o_rejects.csv").set_index("record_id")["reason"]
    assert s["rows_scored"] == 3 and s["rows_rejected"] == 5
    assert rej[bad.loc[0, "tx_id"]] == "non-numeric value in Amount"
    assert rej[bad.loc[1, "tx_id"]] == "Amount out of range"
    assert rej[bad.loc[2, "tx_id"]] == "missing Time"
    assert "V-features missing" in rej[bad.loc[3, "tx_id"]]
    assert rej[bad.loc[4, "tx_id"]] == "non-finite value in Amount"
    out = pd.read_csv(tmp_path / "o.csv").set_index("record_id")
    assert out.loc[bad.loc[5, "tx_id"], "n_imputed"] == 1  # imputed, still scored


def test_a_rejected_row_does_not_change_other_rows_scores(tmp_path, csv_in):
    path, df = csv_in
    clean = run_batch(path, tmp_path / "clean.csv")
    dirty = df.copy().astype({"Amount": object})
    dirty.loc[10, "Amount"] = "garbage"
    dirty.to_csv(tmp_path / "dirty.csv", index=False)
    run_batch(tmp_path / "dirty.csv", tmp_path / "dirty_out.csv")
    a = pd.read_csv(tmp_path / "clean.csv").drop(index=10).reset_index(drop=True)
    b = pd.read_csv(tmp_path / "dirty_out.csv").reset_index(drop=True)
    np.testing.assert_allclose(a["fraud_probability"], b["fraud_probability"], atol=1e-12)
    assert clean["rows_rejected"] == 0


def test_file_where_every_row_is_bad_yields_empty_output_not_a_crash(tmp_path, csv_in):
    df = csv_in[1].copy()
    df["Amount"] = -1.0
    df.to_csv(tmp_path / "allbad.csv", index=False)
    code = cli("--input", tmp_path / "allbad.csv", "--output", tmp_path / "o.csv")
    assert code == EXIT_HIGH_REJECT_RATE  # 100% rejected > default 10% limit
    assert len(pd.read_csv(tmp_path / "o.csv")) == 0 and len(pd.read_csv(tmp_path / "o_rejects.csv")) == 100


def test_reject_rate_limit_is_configurable(tmp_path, csv_in):
    df = csv_in[1].copy().astype({"Amount": object})
    df.loc[:4, "Amount"] = "bad"  # 5% rejected
    df.to_csv(tmp_path / "in.csv", index=False)
    assert cli("--input", tmp_path / "in.csv", "--output", tmp_path / "a.csv") == EXIT_OK
    assert cli("--input", tmp_path / "in.csv", "--output", tmp_path / "b.csv", "--max-reject-rate", 0.01) == EXIT_HIGH_REJECT_RATE


# ----------------------------------------------------------------------------- fatal errors
def test_missing_required_column_is_fatal_and_leaves_no_files(tmp_path, csv_in):
    path, df = csv_in
    df.drop(columns=["Amount"]).to_csv(tmp_path / "nocol.csv", index=False)
    assert cli("--input", tmp_path / "nocol.csv", "--output", tmp_path / "o.csv") == EXIT_FATAL
    assert list(tmp_path.glob("o*")) == []  # no output, no rejects, no .tmp leftovers


def test_missing_input_file_is_fatal(tmp_path):
    assert cli("--input", tmp_path / "nope.csv", "--output", tmp_path / "o.csv") == EXIT_FATAL


def test_completely_empty_file_is_fatal(tmp_path):
    (tmp_path / "empty.csv").write_text("")
    assert cli("--input", tmp_path / "empty.csv", "--output", tmp_path / "o.csv") == EXIT_FATAL


def test_header_only_file_produces_empty_wellformed_output(tmp_path, csv_in):
    csv_in[1].head(0).to_csv(tmp_path / "hdr.csv", index=False)
    assert cli("--input", tmp_path / "hdr.csv", "--output", tmp_path / "o.csv") == EXIT_OK
    assert list(pd.read_csv(tmp_path / "o.csv").columns) == ["record_id", "fraud_probability", "is_fraud", "n_imputed", "scoring_mode"]


def test_missing_artifacts_are_fatal(tmp_path, csv_in):
    assert cli("--input", csv_in[0], "--output", tmp_path / "o.csv", "--artifacts-dir", tmp_path / "none") == EXIT_FATAL


def test_mid_run_failure_leaves_no_partial_output(tmp_path, csv_in, monkeypatch):
    calls = {"n": 0}
    real_score = FraudScorer.score_safe

    def flaky(self, X):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash in chunk 2")
        return real_score(self, X)

    monkeypatch.setattr(predict_batch.FraudScorer, "score_safe", flaky)
    assert cli("--input", csv_in[0], "--output", tmp_path / "o.csv", "--chunk-size", 30) == EXIT_FATAL
    assert calls["n"] == 2
    assert list(tmp_path.glob("o*")) == []  # chunk 1 was written to a temp file that got cleaned up


# ----------------------------------------------------------------------------- real CLI entrypoint
def test_module_entrypoint_works_in_a_fresh_process(tmp_path, csv_in):
    root = ARTIFACTS_DIR.parent
    run = subprocess.run(
        [sys.executable, "-m", "serving.predict_batch", "--input", str(csv_in[0]), "--output", str(tmp_path / "o.csv")],
        cwd=root, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "DONE rows_in=100 scored=100" in run.stderr  # execution status is logged
    assert len(pd.read_csv(tmp_path / "o.csv")) == 100


# ----------------------------------------------------------------------------- critical-feature policy
def test_rows_missing_a_critical_feature_are_answered_by_the_fallback(tmp_path, csv_in):
    path, df = csv_in
    crit = FraudScorer(ARTIFACTS_DIR).critical_features[0]
    df = df.copy()
    df.loc[[3, 4, 50], crit] = np.nan
    df.to_csv(tmp_path / "crit.csv", index=False)
    s = run_batch(tmp_path / "crit.csv", tmp_path / "o.csv")
    res = pd.read_csv(tmp_path / "o.csv")
    assert s["rows_scored_by_fallback"] == 3 and s["rows_rejected"] == 0 and s["critical_features"] == [crit]
    assert res.loc[[3, 4, 50], "scoring_mode"].isin(["fallback_rule", "fallback_prior"]).all()
    assert (res.drop(index=[3, 4, 50])["scoring_mode"] == "model").all()
    assert (res.loc[[3, 4, 50], "n_imputed"] == 1).all()  # still reported as imputed/missing


def test_fallback_rows_do_not_change_the_scores_of_other_rows(tmp_path, csv_in):
    path, df = csv_in
    crit = FraudScorer(ARTIFACTS_DIR).critical_features[0]
    run_batch(path, tmp_path / "clean.csv")
    dirty = df.copy()
    dirty.loc[10, crit] = np.nan
    dirty.to_csv(tmp_path / "dirty.csv", index=False)
    run_batch(tmp_path / "dirty.csv", tmp_path / "dirty_out.csv")
    a = pd.read_csv(tmp_path / "clean.csv").drop(index=10)
    b = pd.read_csv(tmp_path / "dirty_out.csv").drop(index=10)
    np.testing.assert_allclose(a["fraud_probability"], b["fraud_probability"], atol=1e-12)


def test_too_many_missing_still_rejects_before_the_fallback_is_considered(tmp_path, csv_in):
    path, df = csv_in
    df = df.copy()
    df.loc[0, [f"V{i}" for i in range(1, 9)]] = np.nan  # 8 missing, including the critical feature
    df.to_csv(tmp_path / "x.csv", index=False)
    s = run_batch(tmp_path / "x.csv", tmp_path / "o.csv")
    assert s["rows_rejected"] == 1 and s["rows_scored_by_fallback"] == 0
