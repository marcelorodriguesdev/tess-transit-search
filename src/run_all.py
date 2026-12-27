"""Run the complete analysis: ``python -m src.run_all``."""

import argparse
import logging
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import crossmatch, download, monitor, report, vetting
from src.access_log import download_date, record_accesses
from src.config import Config, load_config
from src.injection import remove_signals, run_injections, summarize_completeness
from src.preprocess import (
    MINUTES_PER_DAY,
    Ephemeris,
    SectorLightCurve,
    load_sector,
    mask_signals,
    prepare_light_curve,
)
from src.search import HOURS_PER_DAY, Detection, search_target

LOGGER = logging.getLogger(__name__)
MAST_QUERY_URL = "https://mast.stsci.edu/api/v0/invoke"
DETECTION_COLUMNS = [
    "detection_id",
    "tic_id",
    "period_days",
    "t0_btjd",
    "t0_bjd_tdb",
    "duration_hours",
    "depth_ppm",
    "snr",
    "sde",
    "statistic",
    "n_transits",
    "sectors",
    "search_profile",
    "classification",
    "match_name",
    "match_period_ratio",
    "match_epoch_offset_days",
    "same_period_other_epoch",
]
RESULT_FILES = {
    "inventory": "lightcurve_inventory.csv",
    "tces": "tce_matches_source.csv",
    "detections": "detections.csv",
    "vetting": "vetting.csv",
}
VETTING_COLUMNS = [
    "detection_id",
    "tic_id",
    "check",
    "result",
    "value",
    "detail",
    "status",
]


@dataclass(frozen=True)
class ProjectPaths:
    """Locations of inputs and outputs, all below the project root."""

    root: Path

    @property
    def raw(self) -> Path:
        """Raw data directory."""
        return self.root / "data" / "raw"

    @property
    def results(self) -> Path:
        """Results directory."""
        return self.root / "results"

    @property
    def targets(self) -> Path:
        """Target list."""
        return self.root / "config" / "targets.csv"

    @property
    def manifest(self) -> Path:
        """Manifest of analyzed sectors."""
        return self.root / "data" / "manifest.json"

    @property
    def access_log(self) -> Path:
        """Access log."""
        return self.root / "references" / "access_log.csv"


def load_targets(
    paths: ProjectPaths,
    toi_table: pd.DataFrame,
    config: Config,
    today: date,
    reselect: bool,
) -> pd.DataFrame:
    """Read the target list, or build it from the selection rule.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    toi_table : pandas.DataFrame
        ExoFOP TOI table.
    config : Config
        Analysis configuration.
    today : date
        Date of the archive queries.
    reselect : bool
        Build a new list even if one exists.

    Returns
    -------
    pandas.DataFrame
        Target list.
    """
    if paths.targets.exists() and not reselect:
        return pd.read_csv(paths.targets)
    targets = download.select_targets(
        download.eligible_stars(toi_table, config.selection),
        download.reliable_sector_query(config.download),
        config.selection,
        config.random_seed,
        config.download.max_workers,
    )
    targets.to_csv(paths.targets, index=False)
    excerpt = "SPOC sector lists for the target selection and light-curve search"
    record_accesses(paths.access_log, [(MAST_QUERY_URL, excerpt, today)])
    return targets


def load_target_sectors(
    inventory: pd.DataFrame, tic_id: int, raw_dir: Path, config: Config
) -> list[SectorLightCurve]:
    """Load the light curves used in the search of one star.

    Parameters
    ----------
    inventory : pandas.DataFrame
        Light-curve inventory (cadence in seconds).
    tic_id : int
        TESS Input Catalog identifier.
    raw_dir : Path
        Raw data directory.
    config : Config
        Analysis configuration.

    Returns
    -------
    list of SectorLightCurve
        Clean light curves, one per sector.
    """
    rows = inventory[
        (inventory["tic_id"] == tic_id)
        & (inventory["cadence_s"] == config.download.search_cadence_s)
    ]
    if rows.empty:
        raise ValueError(f"TIC {tic_id}: no light curve at the search cadence")
    return [
        load_sector(raw_dir / row.file, int(row.sector), row.flux_column)
        for row in rows.itertuples()
    ]


def search_all(
    light_curves: dict[int, list[SectorLightCurve]], config: Config
) -> dict[int, list[Detection]]:
    """Search every star in parallel.

    Parameters
    ----------
    light_curves : dict of int to list of SectorLightCurve
        Clean light curves of each star.
    config : Config
        Analysis configuration.

    Returns
    -------
    dict of int to list of Detection
        Detections of each star.
    """
    with ProcessPoolExecutor(config.search.n_workers) as pool:
        jobs = {
            tic: pool.submit(search_target, sectors, config.preprocess, config.search)
            for tic, sectors in light_curves.items()
        }
        found = {}
        for tic, job in jobs.items():
            found[tic] = job.result()
            LOGGER.info("TIC %s: %d detections", tic, len(found[tic]))
    return found


def tabulate_detections(
    found: dict[int, list[Detection]],
    light_curves: dict[int, list[SectorLightCurve]],
    toi_table: pd.DataFrame,
    tce_table: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Cross-match detections and build the output table.

    Parameters
    ----------
    found : dict of int to list of Detection
        Detections of each star.
    light_curves : dict of int to list of SectorLightCurve
        Light curves, used for the sector list.
    toi_table, tce_table : pandas.DataFrame
        Catalog tables.
    config : Config
        Analysis configuration.

    Returns
    -------
    pandas.DataFrame
        One row per detection (days, BTJD, BJD_TDB, hours, ppm).
    """
    rows = []
    for tic, detections in found.items():
        tois = crossmatch.toi_ephemerides(toi_table, tic)
        tces = crossmatch.tce_ephemerides(tce_table, tic)
        sectors = " ".join(str(s) for s in sorted(c.sector for c in light_curves[tic]))
        for number, item in enumerate(detections, start=1):
            signal = item.ephemeris
            rows.append(
                {
                    "detection_id": f"{tic}-{number:02d}",
                    "tic_id": tic,
                    "period_days": signal.period,
                    "t0_btjd": signal.t0,
                    "t0_bjd_tdb": signal.t0 + crossmatch.BTJD_OFFSET,
                    "duration_hours": signal.duration * HOURS_PER_DAY,
                    "depth_ppm": item.depth_ppm,
                    "snr": item.snr,
                    "sde": item.sde,
                    "statistic": "SDE",
                    "n_transits": item.n_transits,
                    "sectors": sectors,
                    "search_profile": config.profile,
                    **crossmatch.classify_detection(
                        signal, tois, tces, config.crossmatch
                    ),
                }
            )
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def row_ephemeris(row: pd.Series) -> Ephemeris:
    """Read the ephemeris of one detection row.

    Parameters
    ----------
    row : pandas.Series
        Row of the detection table.

    Returns
    -------
    Ephemeris
        Period, T0 (BTJD) and duration in days.
    """
    return Ephemeris(
        float(row["period_days"]),
        float(row["t0_btjd"]),
        float(row["duration_hours"]) / HOURS_PER_DAY,
    )


def vet_new_detections(
    detections: pd.DataFrame,
    light_curves: dict[int, list[SectorLightCurve]],
    targets: pd.DataFrame,
    folded_dir: Path,
    config: Config,
) -> pd.DataFrame:
    """Vet every new detection and save its folded light curve.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detection table.
    light_curves : dict of int to list of SectorLightCurve
        Clean light curves.
    targets : pandas.DataFrame
        Target list with stellar radius and mass in solar units.
    folded_dir : Path
        Output directory of the folded light curves.
    config : Config
        Analysis configuration.

    Returns
    -------
    pandas.DataFrame
        One row per detection and check.
    """
    stars = targets.set_index("tic_id")
    folded_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in detections[detections["classification"] == crossmatch.NEW].iterrows():
        tic, name = int(row["tic_id"]), row["detection_id"]
        same_star = detections[detections["tic_id"] == tic]
        signals = [row_ephemeris(item) for _, item in same_star.iterrows()]
        signal = row_ephemeris(row)
        time, flux = prepare_light_curve(light_curves[tic], signals, config.preprocess)
        others = [item for item in signals if item != signal]
        width = config.preprocess.mask_width_factor
        keep = ~mask_signals(time, others, width)
        time, flux = time[keep], flux[keep]
        checks = vetting.run_checks(
            time,
            flux,
            signal,
            (
                float(stars.loc[tic, "stellar_radius_rsun"]),
                float(stars.loc[tic, "stellar_mass_msun"]),
            ),
            config.preprocess.bin_minutes / MINUTES_PER_DAY,
            width,
            config.search,
            config.vetting,
        )
        status = vetting.assign_status(checks)
        phase, ppm = vetting.fold_light_curve(
            time, flux, signal, config.vetting.folded_bins
        )
        folded = pd.DataFrame({"phase": np.round(phase, 5), "flux_ppm": ppm.round(1)})
        folded.to_csv(folded_dir / f"{name}.csv", index=False)
        rows += [
            {
                "detection_id": name,
                "tic_id": tic,
                "check": check.name,
                "result": check.status,
                "value": check.value,
                "detail": check.detail,
                "status": status,
            }
            for check in checks
        ]
    return pd.DataFrame(rows, columns=VETTING_COLUMNS)


def run_completeness(
    detections: pd.DataFrame,
    light_curves: dict[int, list[SectorLightCurve]],
    results_dir: Path,
    config: Config,
) -> None:
    """Run the injection-recovery test and save its outputs.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detections removed from the light curves before injection.
    light_curves : dict of int to list of SectorLightCurve
        Clean light curves.
    results_dir : Path
        Output directory.
    config : Config
        Analysis configuration.
    """
    cleaned = {}
    for tic, sectors in light_curves.items():
        rows = detections[detections["tic_id"] == tic]
        signals = [row_ephemeris(row) for _, row in rows.iterrows()]
        width = config.preprocess.mask_width_factor
        cleaned[tic] = remove_signals(sectors, signals, width)
    recoveries = run_injections(cleaned, config)
    recoveries.to_csv(results_dir / "injections.csv", index=False)
    completeness = summarize_completeness(recoveries, config.injection)
    completeness.to_csv(results_dir / "completeness.csv", index=False)
    report.plot_completeness(completeness, results_dir / "completeness.png")


def analyze(
    paths: ProjectPaths,
    targets: pd.DataFrame,
    toi_table: pd.DataFrame,
    config: Config,
    today: date,
    refresh: bool,
) -> dict[str, object]:
    """Download, search, cross-match and vet a list of stars.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    targets : pandas.DataFrame
        Stars to analyze.
    toi_table : pandas.DataFrame
        ExoFOP TOI table.
    config : Config
        Analysis configuration.
    today : date
        Current date.
    refresh : bool
        Download the current TCE index instead of using a saved snapshot.

    Returns
    -------
    dict
        Keys ``inventory``, ``tces``, ``detections``, ``vetting`` and
        ``light_curves``.
    """
    tics = [int(tic) for tic in targets["tic_id"]]
    inventory = download.download_all_light_curves(tics, paths.raw, config.download)
    record_accesses(
        paths.access_log,
        [
            (
                row.url,
                f"SPOC light curve, TIC {row.tic_id}, sector {row.sector}",
                download_date(paths.raw / row.file),
            )
            for row in inventory.itertuples()
        ],
    )
    sectors = {int(sector) for sector in inventory["sector"]}
    index = download.snapshot_path(
        paths.raw / "tce", "index_{date}.html", today, refresh
    )
    tces, sources = download.fetch_tce_table(tics, sectors, index, config.download)
    record_accesses(
        paths.access_log,
        [
            (url, "TCE statistics: period, epoch, duration, depth", download_date(path))
            for url, path in sources
        ],
    )
    curves = {
        tic: load_target_sectors(inventory, tic, paths.raw, config) for tic in tics
    }
    found = search_all(curves, config)
    detections = tabulate_detections(found, curves, toi_table, tces, config)
    vetted = vet_new_detections(
        detections, curves, targets, paths.results / "folded", config
    )
    return {
        "inventory": inventory,
        "tces": tces,
        "detections": detections,
        "vetting": vetted,
        "light_curves": curves,
    }


def save_outputs(
    paths: ProjectPaths,
    tables: dict[str, pd.DataFrame],
    n_targets: int,
    toi_date: str,
    config: Config,
    today: date,
) -> None:
    """Write tables, figure, summary and manifest.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    tables : dict of str to pandas.DataFrame
        Tables ``inventory``, ``tces``, ``detections`` and ``vetting``.
    n_targets : int
        Number of stars searched.
    toi_date : str
        Latest modification date in the TOI table.
    config : Config
        Analysis configuration.
    today : date
        Run date.
    """
    for key, name in RESULT_FILES.items():
        tables[key].to_csv(paths.results / name, index=False)
    detections, inventory = tables["detections"], tables["inventory"]
    report.plot_detections(detections, paths.results / "detections.png")
    summary = report.build_summary(
        detections, tables["vetting"], n_targets, toi_date, config, today
    )
    report.write_json(paths.results / "summary.json", summary)
    cadence = config.download.search_cadence_s
    used = inventory[inventory["cadence_s"] == cadence]
    sectors = {
        int(tic): sorted({int(s) for s in rows["sector"]})
        for tic, rows in used.groupby("tic_id")
    }
    manifest = monitor.build_manifest(sectors, cadence, today)
    monitor.write_manifest(paths.manifest, manifest)


def run_full(
    paths: ProjectPaths, config: Config, today: date, reselect: bool, skip: bool
) -> None:
    """Run every step for all targets.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    config : Config
        Analysis configuration.
    today : date
        Run date.
    reselect : bool
        Rebuild the target list.
    skip : bool
        Skip the injection-recovery test and keep its previous outputs.
    """
    toi_table = fetch_toi_table(paths, config, today, refresh=False)
    targets = load_targets(paths, toi_table, config, today, reselect)
    shutil.rmtree(paths.results / "folded", ignore_errors=True)
    tables = analyze(paths, targets, toi_table, config, today, refresh=False)
    curves = tables.pop("light_curves")
    selected = toi_table[toi_table["TIC ID"].isin(targets["tic_id"])]
    selected.to_csv(paths.results / "toi_matches_source.csv", index=False)
    date_label = download.toi_table_date(toi_table)
    save_outputs(paths, tables, len(targets), date_label, config, today)
    if not skip:
        run_completeness(tables["detections"], curves, paths.results, config)


def fetch_toi_table(
    paths: ProjectPaths, config: Config, today: date, refresh: bool
) -> pd.DataFrame:
    """Download the TOI table once and log the access.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    config : Config
        Analysis configuration.
    today : date
        Current date.
    refresh : bool
        Download the current table instead of using a saved snapshot.

    Returns
    -------
    pandas.DataFrame
        ExoFOP TOI table (BJD, days, hours, ppm).
    """
    url = config.download.toi_url
    path = download.snapshot_path(paths.raw, "exofop_toi_{date}.csv", today, refresh)
    download.download_file(url, path, config.download.timeout_s)
    excerpt = "TOI table: " + ", ".join(download.TOI_COLUMNS)
    record_accesses(paths.access_log, [(url, excerpt, download_date(path))])
    return download.read_toi_table(path)


def run_incremental(paths: ProjectPaths, config: Config, today: date) -> bool:
    """Reanalyze only the stars that have new sectors.

    Parameters
    ----------
    paths : ProjectPaths
        Project locations.
    config : Config
        Analysis configuration.
    today : date
        Run date.

    Returns
    -------
    bool
        ``True`` if new sectors were found and results were updated.
    """
    known = monitor.read_manifest(paths.manifest)
    new = monitor.find_new_sectors(
        known,
        download.reliable_sector_query(config.download),
        config.download.search_cadence_s,
    )
    if not new:
        LOGGER.info("No new SPOC sectors")
        return False
    LOGGER.info("New sectors: %s", new)
    excerpt = f"SPOC sector lists of {len(known)} stars"
    record_accesses(paths.access_log, [(MAST_QUERY_URL, excerpt, today)])
    toi_table = fetch_toi_table(paths, config, today, refresh=True)
    all_targets = pd.read_csv(paths.targets)
    targets = all_targets[all_targets["tic_id"].isin(new)]
    for tic in new:
        for old in (paths.results / "folded").glob(f"{tic}-*.csv"):
            old.unlink()
    updated = analyze(paths, targets, toi_table, config, today, refresh=True)
    updated.pop("light_curves")
    previous = {
        key: pd.read_csv(paths.results / name).rename(columns={"ticid": "tic_id"})
        for key, name in RESULT_FILES.items()
    }
    updated["tces"] = updated["tces"].rename(columns={"ticid": "tic_id"})
    merged = {
        key: monitor.replace_targets(previous[key], updated[key], list(new))
        for key in RESULT_FILES
    }
    merged["tces"] = merged["tces"].rename(columns={"tic_id": "ticid"})
    diff = monitor.diff_detections(
        previous["detections"],
        merged["detections"],
        config.crossmatch.period_tolerance_relative,
    )
    diff_dir = paths.results / "diffs"
    diff_dir.mkdir(parents=True, exist_ok=True)
    diff.to_csv(diff_dir / f"detections_{today.isoformat()}.csv", index=False)
    date_label = download.toi_table_date(toi_table)
    save_outputs(paths, merged, len(all_targets), date_label, config, today)
    return True


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    arguments : list of str or None
        Arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--reselect-targets", action="store_true")
    parser.add_argument("--skip-injections", action="store_true")
    parser.add_argument("--incremental", action="store_true")
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:
    """Run the analysis from the command line.

    Parameters
    ----------
    arguments : list of str or None
        Arguments; ``None`` reads ``sys.argv``.
    """
    options = parse_arguments(arguments)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    paths = ProjectPaths(options.root.resolve())
    paths.results.mkdir(parents=True, exist_ok=True)
    config = load_config(paths.root / "config" / "search.yml")
    today = datetime.now(UTC).date()
    LOGGER.info("Profile %s, seed %d", config.profile, config.random_seed)
    if options.incremental:
        run_incremental(paths, config, today)
    else:
        run_full(
            paths, config, today, options.reselect_targets, options.skip_injections
        )


if __name__ == "__main__":
    main()
