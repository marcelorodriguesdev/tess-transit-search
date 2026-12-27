"""End-to-end tests with a fake archive and synthetic light curves."""

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from src import download, run_all
from src.crossmatch import KNOWN_TOI, NEW
from src.injection import Injection, inject_transits
from src.preprocess import Ephemeris
from src.search import Detection
from tests.conftest import make_sectors

TODAY = date(2026, 1, 2)
TIC = 111


@pytest.fixture()
def archive(tmp_path, monkeypatch, signal, config):
    """Replace every download with local synthetic data."""
    paths = run_all.ProjectPaths(tmp_path)
    paths.results.mkdir(parents=True)
    paths.targets.parent.mkdir()
    pd.DataFrame(
        {
            "tic_id": [TIC],
            "stellar_radius_rsun": [1.0],
            "stellar_mass_msun": [1.0],
        }
    ).to_csv(paths.targets, index=False)
    toi = {name: [""] for name in download.TOI_COLUMNS} | {
        "TIC ID": [TIC],
        "TOI": ["9.01"],
        "Period (days)": [signal.period],
        "Epoch (BJD)": [signal.t0 + 2457000],
        "Duration (hours)": [signal.duration * 24],
        "Date Modified": ["2026-01-01"],
    }
    paths.raw.mkdir(parents=True)
    pd.DataFrame(toi).to_csv(paths.raw / "exofop_toi_2026-01-01.csv", index=False)
    pd.DataFrame(toi).to_csv(paths.raw / "exofop_toi_2026-01-02.csv", index=False)
    (paths.raw / "lc.fits").touch()
    inventory = pd.DataFrame(
        {
            "tic_id": [TIC, TIC],
            "sector": [1, 2],
            "cadence_s": [120, 120],
            "n_points": [10, 10],
            "flux_column": ["pdcsap_flux"] * 2,
            "file": ["lc.fits"] * 2,
            "url": ["https://a/1", "https://a/2"],
        }
    )
    tces = pd.DataFrame(columns=[*download.TCE_COLUMNS, "search"])
    curves = inject_transits(make_sectors(), Injection(TIC, signal, 2000.0, 0, 0), 0.15)
    monkeypatch.setattr(
        download, "download_all_light_curves", lambda *a: inventory.copy()
    )
    monkeypatch.setattr(download, "fetch_tce_table", lambda *a: (tces, []))
    monkeypatch.setattr(run_all, "load_sector", lambda p, s, f: curves[s - 1])
    return paths


def test_full_run_writes_outputs_and_is_reproducible(archive, config):
    small = replace(
        config,
        injection=replace(
            config.injection,
            period_edges_days=[2.0, 4.0],
            depth_edges_ppm=[2000, 3000],
            n_per_cell=2,
        ),
    )
    run_all.run_full(archive, small, TODAY, reselect=False, skip=False)
    first = (archive.results / "detections.csv").read_bytes()
    table = pd.read_csv(archive.results / "detections.csv")
    assert table["classification"].tolist() == [KNOWN_TOI]
    assert table["match_name"].tolist() == ["TOI-9.01"]
    assert (archive.results / "completeness.png").exists()
    assert json.loads(archive.manifest.read_text())["targets"] == {str(TIC): [1, 2]}
    assert "https://a/1" in archive.access_log.read_text()
    run_all.run_full(archive, small, TODAY, reselect=False, skip=True)
    assert (archive.results / "detections.csv").read_bytes() == first


def test_incremental_run(archive, config, monkeypatch):
    run_all.run_full(archive, config, TODAY, reselect=False, skip=True)
    monkeypatch.setattr(download, "query_spoc_sectors", lambda tic, cadence: [1, 2])
    assert run_all.run_incremental(archive, config, TODAY) is False
    monkeypatch.setattr(download, "query_spoc_sectors", lambda tic, cadence: [1, 2, 9])
    assert run_all.run_incremental(archive, config, TODAY) is True
    diff = archive.results / "diffs" / "detections_2026-01-02.csv"
    assert pd.read_csv(diff).empty
    assert len(pd.read_csv(archive.results / "detections.csv")) == 1


def test_new_detection_is_vetted(archive, config, signal, tmp_path):
    curves = {TIC: [run_all.load_sector(None, s, "") for s in (1, 2)]}
    found = {TIC: [Detection(signal, 2000.0, 30.0, 12.0, 14)]}
    toi = pd.DataFrame(columns=download.TOI_COLUMNS)
    tce = pd.DataFrame(columns=[*download.TCE_COLUMNS, "search"])
    table = run_all.tabulate_detections(found, curves, toi, tce, config)
    assert table["classification"].tolist() == [NEW]
    assert run_all.row_ephemeris(table.iloc[0]) == Ephemeris(
        signal.period, signal.t0, pytest.approx(signal.duration)
    )
    targets = pd.read_csv(archive.targets)
    checks = run_all.vet_new_detections(
        table, curves, targets, tmp_path / "folded", config
    )
    assert len(checks) == 5
    assert set(checks["status"]) == {"requires follow-up"}
    assert (tmp_path / "folded" / f"{TIC}-01.csv").exists()


def test_search_all_and_missing_cadence(archive, config):
    empty = pd.DataFrame({"tic_id": [], "cadence_s": []})
    with pytest.raises(ValueError, match="no light curve"):
        run_all.load_target_sectors(empty, TIC, archive.raw, config)
    curves = {TIC: [run_all.load_sector(None, s, "") for s in (1, 2)]}
    assert len(run_all.search_all(curves, config)[TIC]) == 1


def test_load_targets_can_reselect(archive, config, monkeypatch):
    chosen = pd.DataFrame({"tic_id": [5]})
    monkeypatch.setattr(download, "eligible_stars", lambda *a: None)
    monkeypatch.setattr(download, "select_targets", lambda *a: chosen)
    kept = run_all.load_targets(archive, None, config, TODAY, reselect=False)
    assert kept["tic_id"].tolist() == [TIC]
    fresh = run_all.load_targets(archive, None, config, TODAY, reselect=True)
    assert fresh["tic_id"].tolist() == [5]


def test_parse_arguments():
    options = run_all.parse_arguments(["--incremental"])
    assert options.incremental and not options.skip_injections
