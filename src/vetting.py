"""Vetting checks for detections without a catalog match."""

from dataclasses import dataclass

import numpy as np
from astropy import constants, units

from src.config import SearchConfig, VettingConfig
from src.preprocess import Ephemeris
from src.search import TransitDepths, measure_transits, weighted_depth

PASS = "pass"
FAIL = "fail"
NOT_AVAILABLE = "not available"
FOLLOW_UP = "requires follow-up"
REJECTED = "rejected by checks"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one vetting check.

    Attributes
    ----------
    name : str
        Check identifier.
    status : str
        ``pass``, ``fail`` or ``not available``.
    value : float
        Measured quantity, NaN when not available.
    detail : str
        Meaning and unit of the value.
    """

    name: str
    status: str
    value: float
    detail: str


def judge(name: str, value: float, passed: bool, detail: str) -> CheckResult:
    """Build a check result from a measured value.

    Parameters
    ----------
    name : str
        Check identifier.
    value : float
        Measured quantity; a non-finite value means not available.
    passed : bool
        Whether the value meets the limit.
    detail : str
        Meaning and unit of the value.

    Returns
    -------
    CheckResult
        Result with status pass, fail or not available.
    """
    if not np.isfinite(value):
        return CheckResult(name, NOT_AVAILABLE, float("nan"), detail)
    return CheckResult(name, PASS if passed else FAIL, float(value), detail)


def check_odd_even(depths: TransitDepths, max_sigma: float) -> CheckResult:
    """Compare the depths of odd and even transits.

    Parameters
    ----------
    depths : TransitDepths
        Depths and uncertainties in ppm.
    max_sigma : float
        Largest accepted difference, in sigma.

    Returns
    -------
    CheckResult
        Depth difference in sigma. Not available without both parities.
    """
    odd = depths.cycle % 2 == 1
    sigma = float("nan")
    if odd.any() and (~odd).any():
        first, second = (
            weighted_depth(TransitDepths(depths.cycle[s], depths.depth[s], error))
            for s, error in ((odd, depths.error[odd]), (~odd, depths.error[~odd]))
        )
        sigma = abs(first[0] - second[0]) / np.hypot(first[1], second[1])
    detail = "odd/even depth difference in sigma"
    return judge("odd_even", sigma, sigma <= max_sigma, detail)


def check_secondary(depths: TransitDepths, max_sigma: float) -> CheckResult:
    """Look for a significant eclipse at the secondary phase.

    Parameters
    ----------
    depths : TransitDepths
        Depths in ppm measured at the secondary phase.
    max_sigma : float
        Largest accepted significance, in sigma.

    Returns
    -------
    CheckResult
        Secondary depth in sigma.
    """
    sigma = float("nan")
    if depths.depth.size:
        depth, error = weighted_depth(depths)
        sigma = depth / error
    detail = "depth at the secondary phase in sigma"
    return judge("secondary_eclipse", sigma, sigma <= max_sigma, detail)


def check_transit_count(depths: TransitDepths, minimum: int) -> CheckResult:
    """Require a minimum number of observed transits.

    Parameters
    ----------
    depths : TransitDepths
        Measured transits.
    minimum : int
        Smallest accepted count.

    Returns
    -------
    CheckResult
        Number of transits.
    """
    count = depths.depth.size
    detail = "transits with enough data"
    return judge("transit_count", count, count >= minimum, detail)


def longest_duration(period: float, radius_sun: float, mass_sun: float) -> float:
    """Compute the central transit duration for a circular orbit.

    Parameters
    ----------
    period : float
        Orbital period in days.
    radius_sun : float
        Stellar radius in solar radii.
    mass_sun : float
        Stellar mass in solar masses.

    Returns
    -------
    float
        Duration in days for a small planet, or NaN without stellar parameters.
    """
    if not (radius_sun > 0 and mass_sun > 0):
        return float("nan")
    mass = mass_sun * constants.M_sun
    cube = constants.G * mass * (period * units.day) ** 2 / (4 * np.pi**2)
    axis = (cube ** (1 / 3)).to(units.R_sun).value
    if axis <= radius_sun:
        return float("nan")
    return float(period / np.pi * np.arcsin(radius_sun / axis))


def check_duration(
    ephemeris: Ephemeris,
    radius_sun: float,
    mass_sun: float,
    ratio_min: float,
    ratio_max: float,
) -> CheckResult:
    """Compare the duration with a circular orbit around the star.

    Parameters
    ----------
    ephemeris : Ephemeris
        Detected signal, days.
    radius_sun, mass_sun : float
        Stellar radius and mass in solar units (NaN if unknown).
    ratio_min, ratio_max : float
        Accepted range of observed/longest duration.

    Returns
    -------
    CheckResult
        Duration ratio (dimensionless).
    """
    limit = longest_duration(ephemeris.period, radius_sun, mass_sun)
    ratio = ephemeris.duration / limit
    detail = "observed duration / longest circular-orbit duration"
    passed = ratio_min <= ratio <= ratio_max
    return judge("duration_consistency", ratio, passed, detail)


def check_per_transit_snr(
    depths: TransitDepths, minimum_median: float, max_share: float
) -> CheckResult:
    """Require that several transits contribute to the signal.

    Parameters
    ----------
    depths : TransitDepths
        Depths and uncertainties in ppm.
    minimum_median : float
        Smallest accepted median SNR per transit.
    max_share : float
        Largest accepted share of the summed positive SNR in one transit.

    Returns
    -------
    CheckResult
        Median SNR per transit.
    """
    if depths.depth.size == 0:
        return judge("per_transit_snr", float("nan"), False, "median SNR per transit")
    snr = depths.depth / depths.error
    positive = np.clip(snr, 0.0, None)
    share = float(positive.max() / positive.sum()) if positive.any() else 1.0
    median = float(np.median(snr))
    detail = f"median SNR per transit; strongest transit holds {share:.0%} of SNR"
    passed = median >= minimum_median and share <= max_share
    return judge("per_transit_snr", median, passed, detail)


def run_checks(
    time: np.ndarray,
    flux: np.ndarray,
    ephemeris: Ephemeris,
    stellar_radius_mass: tuple[float, float],
    bin_days: float,
    width_factor: float,
    search: SearchConfig,
    settings: VettingConfig,
) -> list[CheckResult]:
    """Run every vetting check on one signal.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days. Other signals must be removed.
    flux : numpy.ndarray
        Detrended flux.
    ephemeris : Ephemeris
        Signal ephemeris, days.
    stellar_radius_mass : tuple of float
        Stellar radius and mass in solar units.
    bin_days : float
        Spacing of the light curve, days.
    width_factor : float
        Mask width in units of the duration.
    search : SearchConfig
        Transit coverage limits.
    settings : VettingConfig
        Check limits.

    Returns
    -------
    list of CheckResult
        One result per check.
    """
    shifted = Ephemeris(
        ephemeris.period,
        ephemeris.t0 + settings.secondary_phase * ephemeris.period,
        ephemeris.duration,
    )
    primary = measure_transits(time, flux, ephemeris, bin_days, width_factor, search)
    secondary = measure_transits(time, flux, shifted, bin_days, width_factor, search)
    return [
        check_odd_even(primary, settings.odd_even_max_sigma),
        check_secondary(secondary, settings.secondary_max_sigma),
        check_transit_count(primary, settings.min_transits),
        check_duration(
            ephemeris,
            *stellar_radius_mass,
            settings.duration_ratio_min,
            settings.duration_ratio_max,
        ),
        check_per_transit_snr(
            primary,
            settings.per_transit_snr_min_median,
            settings.max_single_transit_share,
        ),
    ]


def assign_status(checks: list[CheckResult]) -> str:
    """Summarize the checks as a follow-up status.

    Parameters
    ----------
    checks : list of CheckResult
        Results of every check. An empty list is an error.

    Returns
    -------
    str
        ``rejected by checks`` if any check fails, else ``requires follow-up``.
    """
    if not checks:
        raise ValueError("A status requires at least one check")
    failed = any(check.status == FAIL for check in checks)
    return REJECTED if failed else FOLLOW_UP


def fold_light_curve(
    time: np.ndarray, flux: np.ndarray, ephemeris: Ephemeris, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fold and bin a light curve on an ephemeris.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    flux : numpy.ndarray
        Detrended flux.
    ephemeris : Ephemeris
        Signal ephemeris, days.
    n_bins : int
        Number of phase bins.

    Returns
    -------
    tuple of numpy.ndarray
        Phase of each filled bin (-0.5 to 0.5) and mean relative flux in ppm.
    """
    phase = ((time - ephemeris.t0) / ephemeris.period + 0.5) % 1.0 - 0.5
    index = np.minimum(((phase + 0.5) * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(index, minlength=n_bins)
    sums = np.bincount(index, weights=flux - 1.0, minlength=n_bins)
    filled = counts > 0
    centers = (np.arange(n_bins) + 0.5) / n_bins - 0.5
    return centers[filled], sums[filled] / counts[filled] * 1e6
