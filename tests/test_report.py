import json
from datetime import date

import pandas as pd
import pytest

from src import report
from src.crossmatch import KNOWN_TOI, NEW


@pytest.fixture()
def detections():
    return pd.DataFrame(
        {
            "detection_id": ["1-01", "2-01"],
            "tic_id": [1, 2],
            "period_days": [1.5, 4.0],
            "t0_bjd_tdb": [2458000.1, 2458001.2],
            "duration_hours": [2.0, 3.0],
            "depth_ppm": [500.0, 1500.0],
            "snr": [9.0, 20.0],
            "sde": [8.0, 15.0],
            "n_transits": [10, 5],
            "sectors": ["1 2", "3 4"],
            "classification": [NEW, KNOWN_TOI],
            "match_name": [None, "TOI-1.01"],
        }
    )


@pytest.fixture()
def completeness():
    rows = [
        (low, low * 2, depth, depth * 2, 10, done, done / 10, 0.0, 1.0)
        for low in (1.0, 2.0)
        for depth, done in ((100, 1), (200, 6), (400, 9))
    ]
    names = (
        "period_min_days period_max_days depth_min_ppm depth_max_ppm n_injected "
        "n_recovered completeness completeness_low completeness_high"
    )
    return pd.DataFrame(rows, columns=names.split())


def test_summary_counts_and_versions(detections, config, tmp_path):
    vetting = pd.DataFrame(
        {"detection_id": ["1-01"] * 2, "status": ["rejected by checks"] * 2}
    )
    summary = report.build_summary(
        detections, vetting, 3, "2026-01-01", config, date(2026, 1, 2)
    )
    assert summary["classification_counts"][NEW] == 1
    assert summary["vetting_counts"] == {"rejected by checks": 1}
    assert set(report.software_versions()) >= {"python", "astropy"}
    path = tmp_path / "out" / "summary.json"
    report.write_json(path, summary)
    assert json.loads(path.read_text())["random_seed"] == config.random_seed


def test_static_figures_are_written(detections, completeness, tmp_path):
    figure, axes = report.new_static_figure(4, 3)
    assert axes.figure is figure
    report.plot_detections(detections, tmp_path / "a.png")
    report.plot_completeness(completeness, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 1000
    assert (tmp_path / "b.png").stat().st_size > 1000


def test_completeness_matrix_labels(completeness):
    matrix, periods, depths = report.completeness_matrix(completeness)
    assert matrix.shape == (3, 2)
    assert periods == ["1–2", "2–4"] and depths[0] == "100–200"


def test_interactive_figures(detections, completeness):
    figure = report.interactive_detections(detections)
    assert [trace.showlegend for trace in figure.data] == [None, None, None, False]
    heat = report.interactive_completeness(completeness)
    assert heat.data[0].customdata.shape == (3, 2, 3)
    fold = report.interactive_fold(
        pd.DataFrame({"phase": [0.0, 0.5], "flux_ppm": [-100.0, 0.0]}), 2.0
    )
    assert max(fold.data[0].x) == 24.0
    assert report.style_plotly(fold, 100, "Data").layout.height == 100


def test_detection_limits(completeness):
    limits = report.detection_limits(completeness, 0.5)
    assert limits["depth_limit_ppm"].tolist() == [200, 200]
    assert report.detection_limits(completeness, 0.95)["depth_limit_ppm"].isna().all()


def test_sortable_table_escapes_content(detections):
    markup = report.sortable_table(pd.DataFrame({"a": ["<b>"]}), "Cap")
    assert "&lt;b&gt;" in markup and "<caption>Cap" in markup
    shown = report.format_detections(detections)
    assert shown.loc[0, "Match"] == "" and shown.loc[0, "Depth (ppm)"] == "500"


def test_site_helpers(config):
    assert report.display_text(float("nan"), 1) == "not available"
    assert report.display_text(1.26, 1) == "1.3"
    vetting = pd.DataFrame(
        {
            "detection_id": ["1-01", "2-01"],
            "check": ["odd_even", "odd_even"],
            "result": ["pass", "fail"],
            "value": [1.0, 5.0],
            "detail": ["sigma", "sigma"],
        }
    )
    card = report.candidate_checklist(vetting, "2-01")
    assert card[["Check", "Result", "Value"]].values.tolist() == [
        ["odd even", "fail", "5.00"]
    ]
    table = report.settings_table(config.crossmatch)
    assert "period_tolerance_relative" in table["Parameter"].tolist()
    assert report.reference_page("# Title\n\nText\n") == "Text"


def test_variability_note_and_recovery_by_star():
    assert report.variability_note(4.0, 3.0, -9.0, 0.2) == ""
    note = report.variability_note(0.8, 6.0, -9.0, 0.2)
    assert "31%" in note and "9.0 sigma" in note
    assert "brighter" not in report.variability_note(0.8, 6.0, 2.0, 0.2)
    table = pd.DataFrame({"tic_id": [1, 1, 2], "recovered": [True, False, False]})
    rows = report.recovery_by_star(table).values.tolist()
    assert rows == [[1, 2, 1, "50"], [2, 1, 0, "0"]]
