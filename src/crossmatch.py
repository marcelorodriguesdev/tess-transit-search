"""Compare detections with the TOI list and the TCE list."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from src.config import CrossmatchConfig
from src.preprocess import Ephemeris

BTJD_OFFSET = 2457000.0
HOURS_PER_DAY = 24.0
KNOWN_TOI = "matches a known TOI"
KNOWN_TCE = "matches a known TCE"
NEW = "new"


@dataclass(frozen=True)
class EphemerisMatch:
    """Agreement between two ephemerides.

    Attributes
    ----------
    period_ratio : float or None
        Accepted ratio detected/catalog, or ``None`` if the periods differ.
    epoch_offset : float
        Smallest separation between predicted transits, days.
    is_match : bool
        ``True`` when both period and epoch agree.
    """

    period_ratio: float | None
    epoch_offset: float
    is_match: bool


def match_ephemeris(
    detected: Ephemeris, catalog: Ephemeris, settings: CrossmatchConfig
) -> EphemerisMatch:
    """Compare period (including harmonics) and epoch.

    Parameters
    ----------
    detected, catalog : Ephemeris
        Period, T0 (BTJD) and duration in days.
    settings : CrossmatchConfig
        Relative period tolerance and epoch tolerance in transit durations.

    Returns
    -------
    EphemerisMatch
        Comparison result; the offset is in days.
    """
    base = min(detected.period, catalog.period)
    offset = abs((detected.t0 - catalog.t0 + 0.5 * base) % base - 0.5 * base)
    for ratio in settings.period_ratios:
        expected = ratio * catalog.period
        relative = abs(detected.period - expected) / expected
        if relative <= settings.period_tolerance_relative:
            limit = settings.epoch_tolerance_durations * max(
                detected.duration, catalog.duration
            )
            return EphemerisMatch(ratio, offset, offset <= limit)
    return EphemerisMatch(None, offset, False)


def toi_ephemerides(table: pd.DataFrame, tic_id: int) -> list[tuple[str, Ephemeris]]:
    """Extract periodic TOI ephemerides of one star.

    Parameters
    ----------
    table : pandas.DataFrame
        ExoFOP TOI table (epoch in BJD, period in days, duration in hours).
    tic_id : int
        TESS Input Catalog identifier.

    Returns
    -------
    list of tuple
        TOI name and ephemeris in days (T0 in BTJD). TOIs without a positive
        period are skipped because they cannot be compared.
    """
    rows = table[(table["TIC ID"] == tic_id) & (table["Period (days)"] > 0)]
    return [
        (
            f"TOI-{row['TOI']}",
            Ephemeris(
                float(row["Period (days)"]),
                float(row["Epoch (BJD)"]) - BTJD_OFFSET,
                float(row["Duration (hours)"]) / HOURS_PER_DAY,
            ),
        )
        for _, row in rows.iterrows()
    ]


def tce_ephemerides(table: pd.DataFrame, tic_id: int) -> list[tuple[str, Ephemeris]]:
    """Extract TCE ephemerides of one star.

    Parameters
    ----------
    table : pandas.DataFrame
        MAST TCE statistics (epoch in BTJD, period in days, duration in hours).
    tic_id : int
        TESS Input Catalog identifier.

    Returns
    -------
    list of tuple
        TCE name with its sector range, and ephemeris in days.
    """
    rows = table[(table["ticid"] == tic_id) & (table["tce_period"] > 0)]
    return [
        (
            f"{row['tceid']} ({row['search']})",
            Ephemeris(
                float(row["tce_period"]),
                float(row["tce_time0bt"]),
                float(row["tce_duration"]) / HOURS_PER_DAY,
            ),
        )
        for _, row in rows.iterrows()
    ]


def best_match(
    detected: Ephemeris,
    catalog: Sequence[tuple[str, Ephemeris]],
    settings: CrossmatchConfig,
) -> tuple[str, EphemerisMatch] | None:
    """Select the best catalog match, preferring the period ratio 1.

    Parameters
    ----------
    detected : Ephemeris
        Detected signal, days.
    catalog : sequence of tuple
        Names and ephemerides of catalog signals.
    settings : CrossmatchConfig
        Tolerances.

    Returns
    -------
    tuple or None
        Name and comparison of the best match, or ``None``.
    """
    matches = [
        (name, match_ephemeris(detected, ephemeris, settings))
        for name, ephemeris in catalog
    ]
    accepted = [item for item in matches if item[1].is_match]
    if not accepted:
        return None
    return min(accepted, key=lambda i: (i[1].period_ratio != 1.0, i[1].epoch_offset))


def shared_period_names(
    detected: Ephemeris,
    catalog: Sequence[tuple[str, Ephemeris]],
    settings: CrossmatchConfig,
) -> list[str]:
    """List catalog signals with the same period but another epoch.

    Such a detection can be a secondary eclipse or a residual of a known signal.

    Parameters
    ----------
    detected : Ephemeris
        Detected signal, days.
    catalog : sequence of tuple
        Names and ephemerides of catalog signals.
    settings : CrossmatchConfig
        Tolerances.

    Returns
    -------
    list of str
        Catalog names.
    """
    names = []
    for name, ephemeris in catalog:
        match = match_ephemeris(detected, ephemeris, settings)
        if match.period_ratio is not None and not match.is_match:
            names.append(name)
    return names


def classify_detection(
    detected: Ephemeris,
    tois: Sequence[tuple[str, Ephemeris]],
    tces: Sequence[tuple[str, Ephemeris]],
    settings: CrossmatchConfig,
) -> dict[str, object]:
    """Classify a detection as known TOI, known TCE or new.

    Parameters
    ----------
    detected : Ephemeris
        Detected signal, days.
    tois, tces : sequence of tuple
        Catalog names and ephemerides of the same star.
    settings : CrossmatchConfig
        Tolerances.

    Returns
    -------
    dict
        Keys ``classification``, ``match_name``, ``match_period_ratio``,
        ``match_epoch_offset_days`` and ``same_period_other_epoch``.
    """
    for label, catalog in ((KNOWN_TOI, tois), (KNOWN_TCE, tces)):
        match = best_match(detected, catalog, settings)
        if match is not None:
            return {
                "classification": label,
                "match_name": match[0],
                "match_period_ratio": match[1].period_ratio,
                "match_epoch_offset_days": match[1].epoch_offset,
                "same_period_other_epoch": "",
            }
    shared = shared_period_names(detected, [*tois, *tces], settings)
    return {
        "classification": NEW,
        "match_name": "",
        "match_period_ratio": None,
        "match_epoch_offset_days": None,
        "same_period_other_epoch": "; ".join(shared),
    }
