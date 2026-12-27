from datetime import date

import pytest

from src.access_log import download_date, read_accesses, record_accesses
from src.config import build_section, load_config
from tests.conftest import ROOT

CONFIG = ROOT / "config" / "search.yml"


def test_ci_profile_changes_only_the_search_section():
    production = load_config(CONFIG, profile="production")
    reduced = load_config(CONFIG, profile="ci")
    assert reduced.search.grid_oversampling < production.search.grid_oversampling
    assert reduced.vetting == production.vetting
    assert reduced.search.sde_threshold == production.search.sde_threshold


def test_profile_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("TESS_SEARCH_PROFILE", "ci")
    assert load_config(CONFIG).profile == "ci"
    monkeypatch.setenv("TESS_SEARCH_PROFILE", "typo")
    with pytest.raises(ValueError, match="Unknown profile"):
        load_config(CONFIG)


def test_build_section_reports_missing_keys():
    with pytest.raises(ValueError, match="missing"):
        build_section("crossmatch", {"period_ratios": [1.0]})


def test_record_accesses_skips_same_url_and_date(tmp_path):
    log = tmp_path / "log.csv"
    day = date(2026, 1, 2)
    assert record_accesses(log, [("u", "x", day), ("u", "x", day)]) == 1
    assert record_accesses(log, [("u", "x", date(2026, 1, 3))]) == 1
    rows = read_accesses(log)
    assert [row["access_date"] for row in rows] == ["2026-01-02", "2026-01-03"]
    assert rows[0]["status"] == "verified"


def test_read_accesses_of_missing_file_is_empty(tmp_path):
    assert read_accesses(tmp_path / "none.csv") == []


def test_download_date_uses_the_saved_file(tmp_path):
    import os

    path = tmp_path / "raw.csv"
    path.write_text("x")
    os.utime(path, (1_700_000_000, 1_700_000_000))
    assert download_date(path) == date(2023, 11, 14)
