"""Detect new SPOC sectors and describe changes between searches."""

import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import pandas as pd

DIFF_KEYS = ["tic_id", "period_days", "classification"]


def build_manifest(
    sectors: Mapping[int, list[int]], cadence_s: int, created: date
) -> dict[str, object]:
    """Describe the sectors already analyzed.

    Parameters
    ----------
    sectors : mapping of int to list of int
        Analyzed sectors of each TIC identifier.
    cadence_s : int
        Cadence in seconds.
    created : date
        Date of the analysis.

    Returns
    -------
    dict
        JSON-serializable manifest.
    """
    return {
        "updated": created.isoformat(),
        "cadence_s": cadence_s,
        "targets": {str(tic): sorted(sectors[tic]) for tic in sorted(sectors)},
    }


def write_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    """Write the manifest as JSON.

    Parameters
    ----------
    path : Path
        Output file.
    manifest : mapping
        Output of :func:`build_manifest`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> dict[int, list[int]]:
    """Read the analyzed sectors.

    Parameters
    ----------
    path : Path
        Location of ``data/manifest.json``.

    Returns
    -------
    dict of int to list of int
        Analyzed sectors of each TIC identifier.
    """
    content = json.loads(path.read_text(encoding="utf-8"))
    if "targets" not in content:
        raise ValueError(f"{path} has no 'targets' entry")
    return {int(tic): list(found) for tic, found in content["targets"].items()}


def find_new_sectors(
    known: Mapping[int, list[int]],
    query: Callable[[int, int], list[int]],
    cadence_s: int,
) -> dict[int, list[int]]:
    """Query the archive and list sectors missing from the manifest.

    Parameters
    ----------
    known : mapping of int to list of int
        Analyzed sectors of each TIC identifier.
    query : callable
        Function that returns SPOC sectors for a TIC and a cadence in seconds,
        for example :func:`src.download.query_spoc_sectors`.
    cadence_s : int
        Cadence in seconds.

    Returns
    -------
    dict of int to list of int
        New sectors; stars without new data are omitted.
    """
    new = {
        tic: sorted(set(query(tic, cadence_s)) - set(done))
        for tic, done in known.items()
    }
    return {tic: sectors for tic, sectors in new.items() if sectors}


def replace_targets(
    previous: pd.DataFrame, updated: pd.DataFrame, tic_ids: list[int]
) -> pd.DataFrame:
    """Replace the rows of reanalyzed stars and keep every other row.

    Parameters
    ----------
    previous, updated : pandas.DataFrame
        Tables with a ``tic_id`` column.
    tic_ids : list of int
        Reanalyzed stars.

    Returns
    -------
    pandas.DataFrame
        Merged table sorted by star.
    """
    kept = previous[~previous["tic_id"].isin(tic_ids)]
    parts = [part for part in (kept, updated) if len(part)]
    if not parts:
        return updated
    merged = pd.concat(parts, ignore_index=True)
    return merged.sort_values("tic_id", kind="stable").reset_index(drop=True)


def diff_detections(
    previous: pd.DataFrame, updated: pd.DataFrame, period_tolerance: float
) -> pd.DataFrame:
    """List detections that appeared or disappeared.

    Parameters
    ----------
    previous, updated : pandas.DataFrame
        Detection tables (period in days).
    period_tolerance : float
        Relative period difference below which two detections are the same.

    Returns
    -------
    pandas.DataFrame
        Columns ``change`` (added, removed), star, period and classification.
    """

    def missing_from(rows: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        flags = []
        for _, row in rows.iterrows():
            same = other[other["tic_id"] == row["tic_id"]]["period_days"]
            relative = (same - row["period_days"]).abs() / row["period_days"]
            flags.append(not bool((relative <= period_tolerance).any()))
        return rows.loc[flags, DIFF_KEYS]

    added = missing_from(updated, previous).assign(change="added")
    removed = missing_from(previous, updated).assign(change="removed")
    parts = [part for part in (added, removed) if len(part)]
    columns = ["change", *DIFF_KEYS]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]
