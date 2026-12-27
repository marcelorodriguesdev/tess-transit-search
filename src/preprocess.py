"""Clean, detrend and bin SPOC light curves."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import lightkurve as lk
import numpy as np

from src.config import PreprocessConfig

MINUTES_PER_DAY = 1440.0
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class Ephemeris:
    """Linear transit ephemeris.

    Attributes
    ----------
    period : float
        Orbital period in days.
    t0 : float
        Mid-transit time in BTJD (BJD_TDB - 2457000), days.
    duration : float
        Total transit duration in days.
    """

    period: float
    t0: float
    duration: float


@dataclass(frozen=True)
class SectorLightCurve:
    """Normalized light curve of one sector.

    Attributes
    ----------
    sector : int
        TESS sector number.
    time : numpy.ndarray
        BTJD (BJD_TDB - 2457000), days.
    flux : numpy.ndarray
        Flux divided by the sector median (dimensionless).
    """

    sector: int
    time: np.ndarray
    flux: np.ndarray


def robust_sigma(values: np.ndarray) -> float:
    """Estimate the standard deviation from the median absolute deviation.

    Parameters
    ----------
    values : numpy.ndarray
        Sample in any unit.

    Returns
    -------
    float
        Scatter in the unit of ``values``.
    """
    return float(MAD_TO_SIGMA * np.median(np.abs(values - np.median(values))))


def clean_sector(
    time: np.ndarray, flux: np.ndarray, quality: np.ndarray, sector: int
) -> SectorLightCurve:
    """Keep finite cadences with quality 0 and divide by the median.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        PDCSAP flux in electrons per second.
    quality : numpy.ndarray
        SPOC quality flags.
    sector : int
        TESS sector number.

    Returns
    -------
    SectorLightCurve
        Clean light curve with median 1.
    """
    keep = (quality == 0) & np.isfinite(time) & np.isfinite(flux)
    if not keep.any():
        raise ValueError(f"Sector {sector}: no finite cadence with quality 0")
    median = float(np.median(flux[keep]))
    if median <= 0:
        raise ValueError(f"Sector {sector}: median flux {median} is not positive")
    return SectorLightCurve(sector, time[keep], flux[keep] / median)


def load_sector(path: Path, sector: int, flux_column: str) -> SectorLightCurve:
    """Read one SPOC FITS file and clean it.

    Parameters
    ----------
    path : Path
        SPOC light-curve file.
    sector : int
        TESS sector number.
    flux_column : str
        Flux column name, for example ``pdcsap_flux``.

    Returns
    -------
    SectorLightCurve
        Clean light curve (time in BTJD days, flux dimensionless).
    """
    light_curve = lk.read(path, quality_bitmask="none", flux_column=flux_column)
    return clean_sector(
        np.asarray(light_curve.time.value, dtype=float),
        np.ma.filled(np.ma.asarray(light_curve.flux.value, dtype=float), np.nan),
        np.asarray(light_curve.quality),
        sector,
    )


def in_transit(
    time: np.ndarray, ephemeris: Ephemeris, width_factor: float = 1.0
) -> np.ndarray:
    """Flag times inside a transit window.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    ephemeris : Ephemeris
        Signal ephemeris in days.
    width_factor : float
        Window width in units of the transit duration.

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` in transit.
    """
    half = 0.5 * ephemeris.period
    phase = (time - ephemeris.t0 + half) % ephemeris.period - half
    return np.abs(phase) < 0.5 * width_factor * ephemeris.duration


def mask_signals(
    time: np.ndarray, signals: Sequence[Ephemeris], width_factor: float
) -> np.ndarray:
    """Flag times inside a transit window of any signal.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    signals : sequence of Ephemeris
        Ephemerides in days.
    width_factor : float
        Window width in units of the transit duration.

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` inside any window.
    """
    mask = np.zeros(time.size, dtype=bool)
    for signal in signals:
        mask |= in_transit(time, signal, width_factor)
    return mask


def interior_cadences(
    time: np.ndarray, gap_days: float, trim_days: float
) -> np.ndarray:
    """Flag cadences away from the edges of each continuous segment.

    Parameters
    ----------
    time : numpy.ndarray
        Sorted BTJD, days.
    gap_days : float
        Minimum gap that separates two segments, days.
    trim_days : float
        Length rejected at both ends of each segment, days.

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` for cadences to keep.
    """
    breaks = np.flatnonzero(np.diff(time) > gap_days) + 1
    keep = np.zeros(time.size, dtype=bool)
    for segment in np.split(np.arange(time.size), breaks):
        start, stop = time[segment[0]], time[segment[-1]]
        inside = (time[segment] >= start + trim_days) & (
            time[segment] <= stop - trim_days
        )
        keep[segment] = inside
    return keep


def detrend_sector(
    light_curve: SectorLightCurve,
    signals: Sequence[Ephemeris],
    settings: PreprocessConfig,
) -> SectorLightCurve:
    """Flatten one sector while masking known signals, then trim and clip.

    Parameters
    ----------
    light_curve : SectorLightCurve
        Clean normalized light curve.
    signals : sequence of Ephemeris
        Signals excluded from the trend fit (days).
    settings : PreprocessConfig
        Window in days, clipping in sigma.

    Returns
    -------
    SectorLightCurve
        Detrended light curve with continuum 1.
    """
    time = light_curve.time
    cadence = float(np.median(np.diff(time)))
    window = 2 * int(round(0.5 * settings.flatten_window_days / cadence)) + 1
    mask = mask_signals(time, signals, settings.mask_width_factor)
    if mask.all():
        raise ValueError(f"Sector {light_curve.sector}: every cadence is masked")
    flat = lk.LightCurve(time=time, flux=light_curve.flux).flatten(
        window_length=window,
        polyorder=settings.flatten_polyorder,
        break_tolerance=int(round(settings.gap_days / cadence)),
        niters=settings.flatten_niters,
        sigma=settings.flatten_sigma,
        mask=mask,
    )
    flux = np.asarray(flat.flux.value, dtype=float)
    keep = interior_cadences(time, settings.gap_days, settings.edge_trim_days)
    keep &= np.isfinite(flux)
    limit = 1.0 + settings.outlier_sigma_upper * robust_sigma(flux[keep])
    keep &= flux <= limit
    return SectorLightCurve(light_curve.sector, time[keep], flux[keep])


def bin_flux(
    time: np.ndarray, flux: np.ndarray, bin_days: float
) -> tuple[np.ndarray, np.ndarray]:
    """Average time and flux in fixed-width bins, dropping empty bins.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Normalized flux.
    bin_days : float
        Bin width in days.

    Returns
    -------
    tuple of numpy.ndarray
        Mean time (BTJD, days) and mean flux of each bin.
    """
    _, index, counts = np.unique(
        np.floor(time / bin_days).astype(int), return_inverse=True, return_counts=True
    )
    return (
        np.bincount(index, weights=time) / counts,
        np.bincount(index, weights=flux) / counts,
    )


def prepare_light_curve(
    sectors: Sequence[SectorLightCurve],
    signals: Sequence[Ephemeris],
    settings: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Detrend, bin and join all sectors of one target.

    Parameters
    ----------
    sectors : sequence of SectorLightCurve
        Clean light curves.
    signals : sequence of Ephemeris
        Signals excluded from the trend fit (days).
    settings : PreprocessConfig
        Preprocessing settings.

    Returns
    -------
    tuple of numpy.ndarray
        Time (BTJD, days) and detrended flux (dimensionless), sorted by time.
    """
    if not sectors:
        raise ValueError("At least one sector is required")
    bin_days = settings.bin_minutes / MINUTES_PER_DAY
    parts = []
    for sector in sorted(sectors, key=lambda item: item.time[0]):
        flat = detrend_sector(sector, signals, settings)
        if flat.time.size:
            parts.append(bin_flux(flat.time, flat.flux, bin_days))
    if not parts:
        raise ValueError("No cadence left after detrending")
    return (
        np.concatenate([part[0] for part in parts]),
        np.concatenate([part[1] for part in parts]),
    )
