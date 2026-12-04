"""The report builder reads real result files; guard against stale or half-filled output."""
import re

import pytest

from report import build_report as br
from src.data_pipeline import ARTIFACTS_DIR, RAW_CSV, REPORTS_DIR

needs = pytest.mark.skipif(
    not (RAW_CSV.exists() and (ARTIFACTS_DIR / "model.joblib").exists() and (REPORTS_DIR / "robustness.json").exists()
         and (br.FIG / "pr_curves.png").exists()),
    reason="needs the dataset, artifacts, reports/ and `python -m report.make_figures`")


@pytest.fixture(scope="module")
def html():
    return br.build_html("2099xx0000001", "Test Student", "1 January 2099")


@needs
def test_no_unfilled_placeholders_or_nan_in_the_html(html):
    text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", html)  # ignore embedded images
    text = re.sub(r"<style>.*?</style>", "", text, flags=re.S)
    assert not re.search(r"\{[a-z_]+\}", text), re.findall(r"\{[a-z_]+\}", text)[:5]
    assert not re.search(r">\s*(None|nan|inf|-inf)\s*<", text), "a Python value leaked into a table cell"
    visible = re.sub(r"<[^>]+>", " ", text)
    for bad in (r"nan", r"inf", r"=\s*None", r"NoneType"):
        assert not re.search(bad, visible), bad


@needs
def test_title_page_and_section_6_both_carry_the_repository_link(html):
    assert html.count(f'href="{br.REPO_URL}"') >= 2
    assert "Section 6: Code Repository" in html and "Test Student" in html and "2099xx0000001" in html


@needs
def test_every_figure_and_diagram_is_embedded(html):
    assert html.count("data:image/png;base64,") == 5  # PR curves, confusion matrix, latency, robustness, drift
    assert html.count("<svg") == 3  # split timeline, architecture, degradation ladder


@needs
def test_headline_numbers_match_the_result_files(html):
    m = br.jload("reports/metrics.json")["models"]["LightGBM"]["test"]
    assert f"{m['pr_auc']:.3f}" in html
    n, _ = br.test_counts()
    assert f"All {n} automated tests pass" in html and n > 100
