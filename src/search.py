"""Box Least Squares search for periodic transit-like signals."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

from src.config import PreprocessConfig, SearchConfig
from src.preprocess import (
    MINUTES_PER_DAY,
    Ephemeris,
    SectorLightCurve,
    in_transit,
    mask_signals,
    prepare_light_curve,
    robust_sigma,
)

LOGGER = logging.getLogger(__name__)
HOURS_PER_DAY = 24.0
PPM = 1e6


@dataclass(frozen=True)
class TransitDepths:
    """Depth of each observed transit.

    Attributes
    ----------
    cycle : numpy.ndarray
        Transit number counted from the ephemeris T0.
    depth : numpy.ndarray
        Depth of each transit in ppm.
    error : numpy.ndarray
        One-sigma depth uncertainty in ppm.
    """

    cycle: np.ndarray
    depth: np.ndarray
    error: np.ndarray


@dataclass(frozen=True)
class Detection:
    """Signal found by the search.

    Attributes
    ----------
    ephemeris : Ephemeris
        Period, T0 (BTJD) and duration in days.
    depth_ppm : float
        Weighted mean transit depth in ppm.
    snr : float
        Depth divided by its uncertainty at the transit time scale.
    sde : float
        Signal detection efficiency of the periodogram peak.
    n_transits : int
        Number of transits with enough data.
    """

    ephemeris: Ephemeris
    depth_ppm: float
    snr: float
    sde: float
    n_transits: int


def build_period_grid(baseline_days: float, settings: SearchConfig) -> np.ndarray:
    """Build trial periods whose spacing keeps transits aligned.

    The step is ``period * grid_duration / (baseline * oversampling)``, so the
    accumulated drift over the baseline is a fixed fraction of a transit.

    Parameters
    ----------
    baseline_days : float
        Time between the first and last cadence, days.
    settings : SearchConfig
        Period limits, reference duration (days) and oversampling.

    Returns
    -------
    numpy.ndarray
        Trial periods in days, increasing.
    """
    if baseline_days <= 0:
        raise ValueError(f"Baseline must be positive, got {baseline_days} days")
    step = settings.grid_duration_days / (baseline_days * settings.grid_oversampling)
    span = np.log(settings.period_max_days / settings.period_min_days)
    count = int(np.ceil(span / step)) + 1
    return np.geomspace(settings.period_min_days, settings.period_max_days, count)


def compute_sde(power: np.ndarray, trend_window: int) -> np.ndarray:
    """Convert a periodogram to signal detection efficiency (SDE).

    A running median removes the trend with period. The residual is centered on
    its mean and divided by its standard deviation.

    Parameters
    ----------
    power : numpy.ndarray
        Periodogram (dimensionless).
    trend_window : int
        Width of the running median, in trial periods.

    Returns
    -------
    numpy.ndarray
        SDE of each trial period (dimensionless).
    """
    residual = power - median_filter(power, size=min(trend_window, power.size))
    spread = float(np.std(residual))
    if spread == 0:
        raise ValueError("Periodogram is constant; SDE is undefined")
    return (residual - np.mean(residual)) / spread


def find_best_signal(
    time: np.ndarray, flux: np.ndarray, settings: SearchConfig
) -> tuple[Ephemeris, float]:
    """Find the strongest box-shaped periodic dip.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux with continuum 1.
    settings : SearchConfig
        Search grid.

    Returns
    -------
    tuple of Ephemeris and float
        Best ephemeris (days) and its SDE.
    """
    periods = build_period_grid(float(np.ptp(time)), settings)
    durations = np.asarray(settings.durations_hours) / HOURS_PER_DAY
    model = BoxLeastSquares(time, flux, dy=robust_sigma(flux))
    options = {"objective": "snr", "oversample": settings.bls_phase_oversample}
    coarse = model.power(periods, durations, **options)
    sde = compute_sde(np.asarray(coarse.power), settings.sde_trend_window)
    best = int(np.argmax(sde))
    low = max(best - settings.refine_half_width_steps, 0)
    high = min(best + settings.refine_half_width_steps, periods.size - 1)
    fine_periods = np.linspace(periods[low], periods[high], settings.refine_points)
    fine = model.power(fine_periods, durations, **options)
    peak = int(np.argmax(fine.power))
    ephemeris = Ephemeris(
        period=float(fine.period[peak]),
        t0=float(fine.transit_time[peak]),
        duration=float(fine.duration[peak]),
    )
    return ephemeris, float(sde[best])


def noise_at_duration(
    time: np.ndarray, flux: np.ndarray, ephemeris: Ephemeris, width_factor: float
) -> float:
    """Measure out-of-transit scatter averaged over one transit duration.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux.
    ephemeris : Ephemeris
        Signal excluded from the estimate (days).
    width_factor : float
        Excluded width in units of the transit duration.

    Returns
    -------
    float
        Robust scatter in ppm. It includes correlated noise on this time scale.
    """
    out = ~in_transit(time, ephemeris, width_factor)
    if not out.any():
        raise ValueError("No out-of-transit data to estimate the noise")
    index = np.floor(time[out] / ephemeris.duration).astype(int)
    _, inverse, counts = np.unique(index, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=flux[out]) / counts
    full = counts >= 0.5 * np.max(counts)
    return robust_sigma(means[full]) * PPM


def measure_transits(
    time: np.ndarray,
    flux: np.ndarray,
    ephemeris: Ephemeris,
    bin_days: float,
    width_factor: float,
    settings: SearchConfig,
) -> TransitDepths:
    """Measure the depth of every transit with enough data.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux.
    ephemeris : Ephemeris
        Signal ephemeris, days.
    bin_days : float
        Spacing of the binned light curve, days.
    width_factor : float
        Excluded width around the transit in units of its duration.
    settings : SearchConfig
        Coverage limit and local baseline width.

    Returns
    -------
    TransitDepths
        Depths and uncertainties in ppm.
    """
    noise = noise_at_duration(time, flux, ephemeris, width_factor)
    expected = max(ephemeris.duration / bin_days, 1.0)
    cycles = np.round((time - ephemeris.t0) / ephemeris.period).astype(int)
    offset = np.abs(time - ephemeris.t0 - cycles * ephemeris.period)
    inside = offset < 0.5 * ephemeris.duration
    outer = settings.baseline_width_durations * ephemeris.duration
    nearby = (offset > 0.5 * width_factor * ephemeris.duration) & (offset < outer)
    rows = []
    for cycle in np.unique(cycles[inside]):
        current = cycles == cycle
        transit, local = flux[current & inside], flux[current & nearby]
        if transit.size < settings.min_transit_coverage * expected or not local.size:
            continue
        depth = (np.median(local) - np.mean(transit)) * PPM
        rows.append((cycle, depth, noise * np.sqrt(max(expected / transit.size, 1.0))))
    table = np.array(rows, dtype=float).reshape(-1, 3)
    return TransitDepths(table[:, 0].astype(int), table[:, 1], table[:, 2])


def weighted_depth(depths: TransitDepths) -> tuple[float, float]:
    """Combine transit depths with inverse-variance weights.

    Parameters
    ----------
    depths : TransitDepths
        Depths and uncertainties in ppm.

    Returns
    -------
    tuple of float
        Mean depth and its uncertainty in ppm.
    """
    if depths.depth.size == 0:
        raise ValueError("No transit to combine")
    weights = 1.0 / depths.error**2
    return (
        float(np.sum(weights * depths.depth) / np.sum(weights)),
        float(1.0 / np.sqrt(np.sum(weights))),
    )


def evaluate_signal(
    time: np.ndarray,
    flux: np.ndarray,
    ephemeris: Ephemeris,
    sde: float,
    preprocess: PreprocessConfig,
    settings: SearchConfig,
) -> Detection:
    """Measure depth, SNR and transit count of a periodogram peak.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux.
    ephemeris : Ephemeris
        Signal ephemeris, days.
    sde : float
        SDE of the peak.
    preprocess : PreprocessConfig
        Bin width (minutes) and mask width.
    settings : SearchConfig
        Coverage limits.

    Returns
    -------
    Detection
        Measured signal. Depth and SNR are 0 when no transit has enough data.
    """
    depths = measure_transits(
        time,
        flux,
        ephemeris,
        preprocess.bin_minutes / MINUTES_PER_DAY,
        preprocess.mask_width_factor,
        settings,
    )
    if depths.depth.size == 0:
        return Detection(ephemeris, 0.0, 0.0, sde, 0)
    depth, error = weighted_depth(depths)
    return Detection(ephemeris, depth, depth / error, sde, depths.depth.size)


def passes_thresholds(detection: Detection, settings: SearchConfig) -> bool:
    """Apply the SDE, SNR and transit-count limits.

    Parameters
    ----------
    detection : Detection
        Measured signal.
    settings : SearchConfig
        Dimensionless thresholds.

    Returns
    -------
    bool
        ``True`` when every limit is met.
    """
    return (
        detection.sde >= settings.sde_threshold
        and detection.snr >= settings.snr_threshold
        and detection.n_transits >= settings.min_transits
    )


def search_iteratively(
    time: np.ndarray,
    flux: np.ndarray,
    preprocess: PreprocessConfig,
    settings: SearchConfig,
) -> list[Detection]:
    """Search, remove the strongest signal and repeat.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux.
    preprocess : PreprocessConfig
        Mask width and bin width.
    settings : SearchConfig
        Search grid and thresholds.

    Returns
    -------
    list of Detection
        Signals above threshold, in order of detection.
    """
    found: list[Detection] = []
    for _ in range(settings.max_signals_per_target):
        ephemeris, sde = find_best_signal(time, flux, settings)
        candidate = evaluate_signal(time, flux, ephemeris, sde, preprocess, settings)
        if not passes_thresholds(candidate, settings):
            break
        found.append(candidate)
        keep = ~mask_signals(time, [ephemeris], preprocess.mask_width_factor)
        time, flux = time[keep], flux[keep]
    return found


def search_target(
    sectors: Sequence[SectorLightCurve],
    preprocess: PreprocessConfig,
    settings: SearchConfig,
) -> list[Detection]:
    """Run the blind two-pass search on one target.

    Pass 1 detrends without a mask and finds preliminary signals. Pass 2 masks
    these signals during detrending and repeats the search. No catalog ephemeris
    is used. When pass 1 finds nothing, pass 2 would be identical and is skipped.

    Parameters
    ----------
    sectors : sequence of SectorLightCurve
        Clean light curves of the target.
    preprocess : PreprocessConfig
        Preprocessing settings.
    settings : SearchConfig
        Search grid and thresholds.

    Returns
    -------
    list of Detection
        Signals above threshold.
    """
    time, flux = prepare_light_curve(sectors, [], preprocess)
    preliminary = search_iteratively(time, flux, preprocess, settings)
    if not preliminary:
        return []
    signals = [detection.ephemeris for detection in preliminary]
    time, flux = prepare_light_curve(sectors, signals, preprocess)
    return search_iteratively(time, flux, preprocess, settings)
