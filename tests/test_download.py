import io
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import download


class FakeResponse(io.BytesIO):
    def __init__(self, body, length=None):
        super().__init__(body)
        self.headers = {"Content-Length": str(length or len(body))}


def toi_rows(**changes):
    base = {name: "" for name in download.TOI_COLUMNS}
    base |= {
        "TIC ID": 1,
        "TOI": "10.01",
        "TESS Mag": 10.0,
        "Sectors": "1,2",
        "Date Modified": "2026-01-01 10:00:00",
    }
    return base | changes


def test_download_file_keeps_existing_and_rejects_partial(tmp_path, monkeypatch):
    path = tmp_path / "a" / "x.csv"
    monkeypatch.setattr(download, "urlopen", lambda *a, **k: FakeResponse(b"abc"))
    assert download.download_file("https://x", path, 1).read_bytes() == b"abc"
    monkeypatch.setattr(download, "urlopen", lambda *a, **k: FakeResponse(b"new"))
    assert download.download_file("https://x", path, 1).read_bytes() == b"abc"
    monkeypatch.setattr(download, "urlopen", lambda *a, **k: FakeResponse(b"ab", 9))
    with pytest.raises(OSError, match="Incomplete"):
        download.download_file("https://x", tmp_path / "y.csv", 1)


def test_snapshot_path(tmp_path):
    today = date(2026, 5, 2)
    stem = "toi_{date}.csv"
    first = download.snapshot_path(tmp_path, stem, today, refresh=False)
    assert first.name == "toi_2026-05-02.csv"
    old = tmp_path / "toi_2026-01-01.csv"
    old.touch()
    assert download.snapshot_path(tmp_path, stem, today, refresh=False) == old
    assert download.snapshot_path(tmp_path, stem, today, refresh=True) == first


def test_read_toi_table_checks_columns(tmp_path):
    path = tmp_path / "toi.csv"
    pd.DataFrame([toi_rows()]).to_csv(path, index=False)
    assert download.read_toi_table(path)["TOI"][0] == "10.01"
    path.write_text("TOI\n1.01\n")
    with pytest.raises(ValueError, match="lacks"):
        download.read_toi_table(path)


def test_toi_table_date_accepts_mixed_formats():
    table = pd.DataFrame({"Date Modified": ["2025-07-31 12:59:22", "2026-12-09"]})
    assert download.toi_table_date(table) == "2026-12-09"


def test_eligible_stars(config):
    table = pd.DataFrame(
        [
            toi_rows(TOI="10.02"),
            toi_rows(),
            toi_rows(**{"TIC ID": 2, "TESS Mag": 12.0}),
            toi_rows(**{"TIC ID": 3, "Sectors": "5"}),
        ]
    )
    stars = download.eligible_stars(table, config.selection)
    assert stars["TOI"].tolist() == ["10.01"]


@pytest.mark.parametrize(
    ("name", "sector"),
    [
        ("tess2018206045859-s0001-0000000231663901-0120-s_lc.fits", 1),
        ("tess2020186164531-s0027-0000000231663901-0189-a_fast-lc.fits", 27),
        ("tess2018206190142-s0001-s0036-0000000231663901-00474_dvt.fits", None),
    ],
)
def test_parse_light_curve_sector(name, sector):
    assert download.parse_light_curve_sector(name) == sector


def test_query_spoc_sectors_ignores_other_products(monkeypatch):
    light_curve = "mast:TESS/product/tess1-s{:04d}-0000000000000001-0120-s_lc.fits"
    rows = [
        {"dataURL": light_curve.format(5), "t_exptime": 120.0},
        {"dataURL": light_curve.format(2), "t_exptime": 120.0},
        {"dataURL": light_curve.format(9), "t_exptime": 20.0},
        {"dataURL": "mast:TESS/product/x-s0001-s0036_dvt.fits", "t_exptime": 120.0},
    ]
    monkeypatch.setattr(download.Observations, "query_criteria", lambda **k: rows)
    assert download.query_spoc_sectors(1, 120) == [2, 5]


def test_select_targets_is_seeded_and_applies_limits(config):
    stars = pd.DataFrame([toi_rows(**{"TIC ID": tic}) for tic in range(1, 61)])

    def query(tic, cadence):
        return [1] if tic % 2 else [1, 2]

    first = download.select_targets(stars, query, config.selection, 3, 2)
    again = download.select_targets(stars, query, config.selection, 3, 2)
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 20 and (first["tic_id"] % 2 == 0).all()
    with pytest.raises(ValueError, match="Only"):
        download.select_targets(stars[:10], query, config.selection, 3, 2)


def test_format_targets():
    row = toi_rows(n=2, spoc_sectors="1 2")
    result = download.format_targets(pd.DataFrame([row]))
    assert result.loc[0, "n_spoc_sectors"] == 2
    assert result.loc[0, "first_toi"] == "10.01"


class FakeProduct:
    def __init__(self, uri, path):
        self.table = {"dataURI": [uri], "exptime": np.array([120.0])}
        self.path = path

    def download(self, **options):
        curve = type("Curve", (list,), {"meta": {"FILENAME": str(self.path)}})
        return curve([1, 2, 3])


def test_download_light_curves_builds_inventory(tmp_path, monkeypatch, config):
    name = "tess1-s0007-0000000000000001-0120-s_lc.fits"
    product = FakeProduct(f"mast:TESS/product/{name}", tmp_path / name)
    monkeypatch.setattr(download, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(download.lk, "search_lightcurve", lambda *a, **k: [product])
    table = download.download_all_light_curves([1], tmp_path, config.download)
    assert table.loc[0, ["sector", "cadence_s", "n_points"]].tolist() == [7, 120, 3]
    assert table.loc[0, "file"] == name
    monkeypatch.setattr(download.lk, "search_lightcurve", lambda *a, **k: [])
    with pytest.raises(ValueError, match="no SPOC light curve"):
        download.download_light_curves(1, tmp_path, config.download)


def test_tce_listing_reading_and_fetching(tmp_path, monkeypatch, config):
    names = [
        "tess1-s0001-s0001_dvr-tcestats.csv",
        "tess1-s0002-s0002_dvr-tcestats.csv",
        "tess1-s0001-s0009_dvr-tcestats.csv",
    ]
    page = "".join(f'<a href="/tce/{name}">x</a>' for name in names)
    links = download.list_tce_files(page, {2})
    assert links == [f"/tce/{names[2]}", f"/tce/{names[1]}"]
    with pytest.raises(ValueError, match="no TCE file"):
        download.list_tce_files(page, {50})
    row = {name: 1 for name in download.TCE_COLUMNS} | {"tceid": "1-01"}
    body = "# comment\n" + pd.DataFrame([row, row | {"ticid": 2}]).to_csv(index=False)

    def respond(request, timeout, context):
        is_page = request.full_url == config.download.tce_index_url
        return FakeResponse((page if is_page else body).encode())

    monkeypatch.setattr(download, "urlopen", respond)
    table, sources = download.fetch_tce_table(
        [1], {2}, tmp_path / "index.html", config.download
    )
    assert table["search"].tolist() == ["s0001-s0009", "s0002-s0002"]
    assert len(sources) == 3 and all(path.exists() for _, path in sources)
    assert len(download.read_tce_file(tmp_path / names[1], [2])) == 1


def test_retry_repeats_network_errors_only(monkeypatch):
    waits = []
    monkeypatch.setattr(download.time, "sleep", waits.append)
    results = iter([OSError("refused"), OSError("refused"), "done"])

    def action():
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    assert download.retry(action, "x", 3, 10) == "done"
    assert waits == [10, 20]

    def broken():
        raise KeyError("bug")

    with pytest.raises(KeyError):
        download.retry(broken, "x", 3, 10)

    def refused():
        raise OSError("refused")

    with pytest.raises(OSError, match="refused"):
        download.retry(refused, "x", 2, 10)


def test_sessions_get_a_time_limit(monkeypatch):
    seen = []
    monkeypatch.setattr(
        download.HTTPAdapter, "send", lambda self, r, *a, **k: seen.append(k["timeout"])
    )
    session = download.Session()
    download.limit_waiting_time([session], 7)
    adapter = session.get_adapter("https://mast.stsci.edu")
    assert isinstance(adapter, download.TimeoutAdapter)
    adapter.send(None, timeout=None)
    adapter.send(None, timeout=3)
    assert seen == [7, 3]


def test_download_product_deletes_incomplete_file(tmp_path):
    path = tmp_path / "mastDownload" / "TESS" / "a" / "a_lc.fits"
    path.parent.mkdir(parents=True)
    path.write_text("half")

    class Broken:
        def download(self, **options):
            raise download.LightkurveError("corrupt")

    with pytest.raises(download.LightkurveError):
        download.download_product(Broken(), "mast:x/a_lc.fits", tmp_path, "f")
    assert not path.exists()


def test_reliable_sector_query_retries_service_errors(monkeypatch, config):
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    results = iter([download.RemoteServiceError("Request failed"), [1, 2]])

    def query(tic, cadence):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(download, "query_spoc_sectors", query)
    assert download.reliable_sector_query(config.download)(5, 120) == [1, 2]
