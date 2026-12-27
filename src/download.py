"""Query and download TOIs, SPOC light curves and TCE tables."""

import logging
import re
import shutil
import ssl
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import certifi
import lightkurve as lk
import numpy as np
import pandas as pd
from astroquery.exceptions import RemoteServiceError
from astroquery.mast import Observations
from lightkurve.utils import LightkurveError
from requests import PreparedRequest, RequestException, Response, Session
from requests.adapters import HTTPAdapter

from src.config import DownloadConfig, SelectionConfig

LOGGER = logging.getLogger(__name__)
TOI_COLUMNS = [
    "TIC ID",
    "TOI",
    "TESS Disposition",
    "TFOPWG Disposition",
    "TESS Mag",
    "Source",
    "Epoch (BJD)",
    "Period (days)",
    "Duration (hours)",
    "Depth (ppm)",
    "Stellar Radius (R_Sun)",
    "Stellar Mass (M_Sun)",
    "Sectors",
    "Date TOI Updated (UTC)",
    "Date Modified",
]
TCE_COLUMNS = [
    "tceid",
    "ticid",
    "tce_plnt_num",
    "sectors",
    "tce_period",
    "tce_time0bt",
    "tce_duration",
    "tce_depth",
    "tce_model_snr",
]
TCE_LINK = re.compile(r'href="([^"]*-s(\d{4})-s(\d{4})_dvr-tcestats\.csv)"')
LIGHT_CURVE_NAME = re.compile(r"-s(\d{4})-\d{16}-\d{4}-(?:a_fast|s)[-_]lc\.fits$")
DOWNLOAD_ENDPOINT = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
USER_AGENT = "tess-transit-search"


RETRYABLE_ERRORS = (RequestException, OSError, LightkurveError, RemoteServiceError)


class TimeoutAdapter(HTTPAdapter):
    """HTTP adapter that adds a time limit to requests without one.

    Astroquery sends MAST queries without a time limit, so a lost answer would
    block the pipeline forever.
    """

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        super().__init__()

    def send(
        self, request: PreparedRequest, *args: object, **options: object
    ) -> Response:
        """Send a request with a time limit in seconds."""
        if options.get("timeout") is None:
            options["timeout"] = self.timeout_s
        return super().send(request, *args, **options)


def limit_waiting_time(sessions: list[Session], timeout_s: float) -> None:
    """Apply a time limit to every request of the given sessions.

    Parameters
    ----------
    sessions : list of requests.Session
        Sessions to change.
    timeout_s : float
        Longest wait without an answer, in seconds.
    """
    for session in sessions:
        session.mount("https://", TimeoutAdapter(timeout_s))


def limit_mast_waiting_time(timeout_s: float) -> None:
    """Apply a time limit to the MAST sessions of Astroquery.

    Parameters
    ----------
    timeout_s : float
        Longest wait without an answer, in seconds.
    """
    limit_waiting_time(
        [Observations._session, Observations._portal_api_connection._session],
        timeout_s,
    )


def retry[T](action: Callable[[], T], label: str, attempts: int, wait_s: float) -> T:
    """Repeat an archive access after a network or incomplete-file error.

    Parameters
    ----------
    action : callable
        Access to run.
    label : str
        Description for the log.
    attempts : int
        Largest number of attempts. The last error is raised.
    wait_s : float
        Pause in seconds, multiplied by the attempt number.

    Returns
    -------
    T
        Result of the action.
    """
    for attempt in range(1, attempts):
        try:
            return action()
        except RETRYABLE_ERRORS as error:
            LOGGER.warning("%s: attempt %d failed: %s", label, attempt, error)
            time.sleep(wait_s * attempt)
    return action()


def download_file(url: str, destination: Path, timeout_s: float) -> Path:
    """Download a file once and never overwrite it.

    Parameters
    ----------
    url : str
        HTTP address.
    destination : Path
        Final file. An existing file is kept unchanged.
    timeout_s : float
        Socket timeout in seconds.

    Returns
    -------
    Path
        The destination.
    """
    if destination.exists():
        LOGGER.info("Using saved file %s", destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    unfinished = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    # Some system certificate stores lack the root that signs archive.stsci.edu.
    context = ssl.create_default_context(cafile=certifi.where())
    with (
        urlopen(request, timeout=timeout_s, context=context) as response,
        unfinished.open("wb") as out,
    ):
        shutil.copyfileobj(response, out)
        expected = response.headers.get("Content-Length")
    if expected is not None and unfinished.stat().st_size != int(expected):
        raise OSError(f"Incomplete download of {url}")
    unfinished.rename(destination)
    LOGGER.info("Downloaded %s", url)
    return destination


def snapshot_path(directory: Path, stem: str, today: date, refresh: bool) -> Path:
    """Choose the dated file of a catalog that changes over time.

    Parameters
    ----------
    directory : Path
        Raw data directory.
    stem : str
        File name with a ``{date}`` field, for example ``toi_{date}.csv``.
    today : date
        Current date.
    refresh : bool
        Use today's file even if an older snapshot exists.

    Returns
    -------
    Path
        Newest saved snapshot, or the path of today's snapshot.
    """
    saved = sorted(directory.glob(stem.format(date="*")))
    if saved and not refresh:
        return saved[-1]
    return directory / stem.format(date=today.isoformat())


def read_toi_table(path: Path) -> pd.DataFrame:
    """Read the ExoFOP TOI table and verify its columns.

    Parameters
    ----------
    path : Path
        CSV file downloaded from ExoFOP.

    Returns
    -------
    pandas.DataFrame
        Columns listed in ``TOI_COLUMNS`` (BJD, days, hours, ppm).
    """
    table = pd.read_csv(path, dtype={"TOI": str, "Sectors": str})
    missing = sorted(set(TOI_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"ExoFOP table lacks the columns {missing}")
    return table[TOI_COLUMNS]


def toi_table_date(table: pd.DataFrame) -> str:
    """Return the most recent modification date in the TOI table.

    Parameters
    ----------
    table : pandas.DataFrame
        ExoFOP TOI table.

    Returns
    -------
    str
        Date as YYYY-MM-DD.
    """
    return str(pd.to_datetime(table["Date Modified"], format="ISO8601").max().date())


def eligible_stars(table: pd.DataFrame, settings: SelectionConfig) -> pd.DataFrame:
    """Apply the magnitude limit and keep the first TOI of each star.

    Parameters
    ----------
    table : pandas.DataFrame
        ExoFOP TOI table.
    settings : SelectionConfig
        Magnitude limit and minimum sector count.

    Returns
    -------
    pandas.DataFrame
        One row per star, sorted by TIC identifier.
    """
    listed = table["Sectors"].fillna("").str.split(",").str.len()
    chosen = table[
        (table["TESS Mag"] < settings.tess_mag_max)
        & (listed >= settings.min_spoc_sectors)
    ]
    ordered = chosen.assign(order=chosen["TOI"].astype(float))
    ordered = ordered.sort_values(["TIC ID", "order"]).drop(columns="order")
    return ordered.drop_duplicates("TIC ID").reset_index(drop=True)


def parse_light_curve_sector(uri: str) -> int | None:
    """Read the sector from the name of a SPOC light-curve product.

    Parameters
    ----------
    uri : str
        MAST data URI or file name.

    Returns
    -------
    int or None
        Sector number, or ``None`` for other products (for example DV files).
    """
    match = LIGHT_CURVE_NAME.search(uri)
    return int(match.group(1)) if match else None


def query_spoc_sectors(tic_id: int, cadence_s: int) -> list[int]:
    """Query MAST for the sectors with a SPOC light curve.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    cadence_s : int
        Cadence in seconds.

    Returns
    -------
    list of int
        Sorted distinct sectors.
    """
    rows = Observations.query_criteria(
        target_name=str(tic_id),
        obs_collection="TESS",
        provenance_name="SPOC",
        dataproduct_type="timeseries",
    )
    sectors = set()
    for row in rows:
        sector = parse_light_curve_sector(str(row["dataURL"]))
        if sector is not None and round(float(row["t_exptime"])) == cadence_s:
            sectors.add(sector)
    return sorted(sectors)


def reliable_sector_query(
    settings: DownloadConfig,
) -> Callable[[int, int], list[int]]:
    """Build a sector query with a time limit and retries.

    Parameters
    ----------
    settings : DownloadConfig
        Time limit (seconds), attempts and pause (seconds).

    Returns
    -------
    callable
        Function with the arguments of :func:`query_spoc_sectors`.
    """
    limit_mast_waiting_time(settings.timeout_s)

    def query(tic_id: int, cadence_s: int) -> list[int]:
        return retry(
            partial(query_spoc_sectors, tic_id, cadence_s),
            f"TIC {tic_id} sectors",
            settings.attempts,
            settings.retry_wait_s,
        )

    return query


def select_targets(
    stars: pd.DataFrame,
    query: Callable[[int, int], list[int]],
    settings: SelectionConfig,
    seed: int,
    max_workers: int,
) -> pd.DataFrame:
    """Walk through a seeded random order and keep stars that meet the rule.

    Parameters
    ----------
    stars : pandas.DataFrame
        Output of :func:`eligible_stars`.
    query : callable
        Function that returns SPOC sectors for a TIC and a cadence in seconds.
    settings : SelectionConfig
        Sector limits and number of targets.
    seed : int
        Seed of the random order.
    max_workers : int
        Number of parallel archive queries.

    Returns
    -------
    pandas.DataFrame
        Selected stars with their SPOC sectors.
    """
    order = np.random.default_rng(seed).permutation(len(stars))
    chosen: list[pd.Series] = []
    with ThreadPoolExecutor(max_workers) as pool:
        for start in range(0, order.size, settings.n_targets):
            batch = stars.iloc[order[start : start + settings.n_targets]]
            jobs = [
                pool.submit(query, int(tic), settings.cadence_s)
                for tic in batch["TIC ID"]
            ]
            for (_, star), job in zip(batch.iterrows(), jobs, strict=True):
                sectors = job.result()
                count = len(sectors)
                if settings.min_spoc_sectors <= count <= settings.max_spoc_sectors:
                    listed = " ".join(str(sector) for sector in sectors)
                    chosen.append(
                        pd.concat(
                            [star, pd.Series({"spoc_sectors": listed, "n": count})]
                        )
                    )
            if len(chosen) >= settings.n_targets:
                return format_targets(pd.DataFrame(chosen[: settings.n_targets]))
    raise ValueError(f"Only {len(chosen)} stars meet the selection rule")


def format_targets(selected: pd.DataFrame) -> pd.DataFrame:
    """Rename columns for ``config/targets.csv``.

    Parameters
    ----------
    selected : pandas.DataFrame
        Selected stars with ExoFOP columns, ``spoc_sectors`` and ``n``.

    Returns
    -------
    pandas.DataFrame
        Target list (magnitude; stellar radius and mass in solar units).
    """
    return pd.DataFrame(
        {
            "tic_id": selected["TIC ID"].astype(int),
            "first_toi": selected["TOI"],
            "tess_mag": selected["TESS Mag"],
            "stellar_radius_rsun": selected["Stellar Radius (R_Sun)"],
            "stellar_mass_msun": selected["Stellar Mass (M_Sun)"],
            "n_spoc_sectors": selected["n"].astype(int),
            "spoc_sectors": selected["spoc_sectors"],
        }
    ).reset_index(drop=True)


def download_product(
    product: lk.SearchResult, uri: str, raw_dir: Path, flux_column: str
) -> lk.LightCurve:
    """Download and read one light curve, deleting an incomplete file.

    Parameters
    ----------
    product : lightkurve.SearchResult
        Search result with one row.
    uri : str
        MAST data URI of the product.
    raw_dir : Path
        Raw data directory.
    flux_column : str
        Flux column name.

    Returns
    -------
    lightkurve.LightCurve
        Complete light curve.
    """
    try:
        curve = product.download(
            quality_bitmask="none", flux_column=flux_column, download_dir=str(raw_dir)
        )
    except RETRYABLE_ERRORS:
        for incomplete in raw_dir.glob(f"mastDownload/*/*/{uri.rsplit('/', 1)[1]}"):
            incomplete.unlink()
        raise
    if curve is None:
        raise OSError(f"Download of {uri} returned nothing")
    return curve


def download_light_curves(
    tic_id: int, raw_dir: Path, settings: DownloadConfig
) -> list[dict[str, object]]:
    """Download every SPOC light curve of one star.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    raw_dir : Path
        Raw data directory.
    settings : DownloadConfig
        Mission, author and flux column.

    Returns
    -------
    list of dict
        Inventory rows: sector, cadence (seconds), points, flux column and file.
    """
    limit_mast_waiting_time(settings.timeout_s)
    label = f"TIC {tic_id}"
    limits = (settings.attempts, settings.retry_wait_s)
    found = retry(
        lambda: lk.search_lightcurve(
            label, mission=settings.mission, author=settings.author
        ),
        f"{label} search",
        *limits,
    )
    if len(found) == 0:
        raise ValueError(f"TIC {tic_id}: MAST returned no SPOC light curve")
    rows = []
    for index in range(len(found)):
        product = found[index]
        uri = str(product.table["dataURI"][0])
        curve = retry(
            partial(download_product, product, uri, raw_dir, settings.flux_column),
            uri,
            *limits,
        )
        rows.append(
            {
                "tic_id": tic_id,
                "sector": parse_light_curve_sector(uri),
                "cadence_s": round(float(product.table["exptime"][0])),
                "n_points": len(curve),
                "flux_column": settings.flux_column,
                "file": str(Path(curve.meta["FILENAME"]).relative_to(raw_dir)),
                "url": DOWNLOAD_ENDPOINT + uri,
            }
        )
    LOGGER.info("TIC %s: %d light curves", tic_id, len(rows))
    return rows


def download_all_light_curves(
    tic_ids: list[int], raw_dir: Path, settings: DownloadConfig
) -> pd.DataFrame:
    """Download the light curves of all targets in parallel.

    Parameters
    ----------
    tic_ids : list of int
        TESS Input Catalog identifiers.
    raw_dir : Path
        Raw data directory.
    settings : DownloadConfig
        Download settings.

    Returns
    -------
    pandas.DataFrame
        Inventory of files, sorted by star, sector and cadence (seconds).
    """
    # Lightkurve replaces sys.stdout while it downloads, so threads are not safe.
    with ProcessPoolExecutor(settings.max_workers) as pool:
        jobs = [
            pool.submit(download_light_curves, tic, raw_dir, settings)
            for tic in tic_ids
        ]
        rows = [row for job in jobs for row in job.result()]
    table = pd.DataFrame(rows).sort_values(["tic_id", "sector", "cadence_s"])
    return table.reset_index(drop=True)


def list_tce_files(html: str, sectors: set[int]) -> list[str]:
    """Select the TCE files that can contain the targets.

    Parameters
    ----------
    html : str
        MAST bulk-download page.
    sectors : set of int
        Sectors in which any target has a SPOC light curve.

    Returns
    -------
    list of str
        Links to single-sector files of those sectors and to every multi-sector
        file whose range includes one of them.
    """
    links = []
    for link, first, last in TCE_LINK.findall(html):
        if any(int(first) <= sector <= int(last) for sector in sectors):
            links.append(link)
    if not links:
        raise ValueError("The MAST page lists no TCE file for the target sectors")
    return sorted(set(links))


def read_tce_file(path: Path, tic_ids: list[int]) -> pd.DataFrame:
    """Read a TCE statistics file and keep the target stars.

    Parameters
    ----------
    path : Path
        MAST CSV file.
    tic_ids : list of int
        TESS Input Catalog identifiers.

    Returns
    -------
    pandas.DataFrame
        Columns of ``TCE_COLUMNS`` (days, BTJD, hours, ppm) plus ``search``.
    """
    table = pd.read_csv(path, comment="#", dtype={"tceid": str})
    missing = sorted(set(TCE_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"{path.name} lacks the columns {missing}")
    subset = table.loc[table["ticid"].isin(tic_ids), TCE_COLUMNS]
    first_last = re.search(r"-(s\d{4}-s\d{4})_", path.name)
    if first_last is None:
        raise ValueError(f"Unexpected TCE file name {path.name}")
    return subset.assign(search=first_last.group(1))


def fetch_tce_table(
    tic_ids: list[int], sectors: set[int], index: Path, settings: DownloadConfig
) -> tuple[pd.DataFrame, list[tuple[str, Path]]]:
    """Download the relevant TCE files and join the target rows.

    Parameters
    ----------
    tic_ids : list of int
        TESS Input Catalog identifiers.
    sectors : set of int
        Sectors with target data.
    index : Path
        Dated copy of the MAST bulk-download page. TCE files are saved beside it.
    settings : DownloadConfig
        Archive addresses and timeout in seconds.

    Returns
    -------
    tuple of pandas.DataFrame and list of tuple
        TCEs of the targets, and the URL and local file of every source used.
    """
    download_file(settings.tce_index_url, index, settings.timeout_s)
    links = list_tce_files(index.read_text(encoding="utf-8"), sectors)
    urls = [urljoin(settings.archive_root_url, link) for link in links]
    with ThreadPoolExecutor(settings.tce_max_workers) as pool:
        jobs = [
            pool.submit(
                retry,
                partial(
                    download_file,
                    url,
                    index.parent / url.rsplit("/", 1)[1],
                    settings.timeout_s,
                ),
                url,
                settings.attempts,
                settings.retry_wait_s,
            )
            for url in urls
        ]
        paths = [job.result() for job in jobs]
    parts = [read_tce_file(path, tic_ids) for path in paths]
    table = pd.concat([part for part in parts if len(part)], ignore_index=True)
    sources = [(settings.tce_index_url, index), *zip(urls, paths, strict=True)]
    return table, sources
