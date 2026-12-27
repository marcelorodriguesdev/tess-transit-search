"""Injection-recovery test of the search."""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.config import Config, InjectionConfig
from src.crossmatch import match_ephemeris
from src.preprocess import Ephemeris, SectorLightCurve, mask_signals
from src.search import HOURS_PER_DAY, PPM, search_target


@dataclass(frozen=True)
class Injection:
    """Synthetic transit signal.

    Attributes
    ----------
    tic_id : int
        Star that receives the signal.
    ephemeris : Ephemeris
        Period, T0 (BTJD) and duration in days.
    depth_ppm : float
        Depth in ppm.
    period_bin, depth_bin : int
        Cell of the completeness grid.
    """

    tic_id: int
    ephemeris: Ephemeris
    depth_ppm: float
    period_bin: int
    depth_bin: int


def trapezoid_transit(
    time: np.ndarray, ephemeris: Ephemeris, depth_ppm: float, ingress_fraction: float
) -> np.ndarray:
    """Compute a trapezoidal transit model.

    Parameters
    ----------
    time : numpy.ndarray
        BTJD, days.
    ephemeris : Ephemeris
        Period, T0 and total duration in days.
    depth_ppm : float
        Depth in ppm.
    ingress_fraction : float
        Ingress time divided by the total duration, between 0 and 0.5.

    Returns
    -------
    numpy.ndarray
        Relative flux, 1 out of transit.
    """
    if not 0 < ingress_fraction <= 0.5:
        raise ValueError(f"Ingress fraction {ingress_fraction} is outside (0, 0.5]")
    half = 0.5 * ephemeris.period
    offset = np.abs((time - ephemeris.t0 + half) % ephemeris.period - half)
    ingress = ingress_fraction * ephemeris.duration
    shape = np.clip((0.5 * ephemeris.duration - offset) / ingress, 0.0, 1.0)
    return 1.0 - depth_ppm / PPM * shape


def inject_transits(
    sectors: Sequence[SectorLightCurve], injection: Injection, ingress_fraction: float
) -> list[SectorLightCurve]:
    """Multiply normalized light curves by a synthetic transit model.

    Parameters
    ----------
    sectors : sequence of SectorLightCurve
        Light curves before detrending.
    injection : Injection
        Synthetic signal (days, ppm).
    ingress_fraction : float
        Ingress time divided by the total duration.

    Returns
    -------
    list of SectorLightCurve
        New light curves; the inputs are not modified.
    """
    return [
        replace(
            sector,
            flux=sector.flux
            * trapezoid_transit(
                sector.time, injection.ephemeris, injection.depth_ppm, ingress_fraction
            ),
        )
        for sector in sectors
    ]


def remove_signals(
    sectors: Sequence[SectorLightCurve],
    signals: Sequence[Ephemeris],
    width_factor: float,
) -> list[SectorLightCurve]:
    """Delete in-transit cadences of signals already detected.

    Parameters
    ----------
    sectors : sequence of SectorLightCurve
        Clean light curves.
    signals : sequence of Ephemeris
        Detected signals, days.
    width_factor : float
        Deleted width in units of the duration.

    Returns
    -------
    list of SectorLightCurve
        Light curves without those cadences.
    """
    cleaned = []
    for sector in sectors:
        keep = ~mask_signals(sector.time, signals, width_factor)
        cleaned.append(replace(sector, time=sector.time[keep], flux=sector.flux[keep]))
    return cleaned


def draw_injections(
    start_times: dict[int, float], settings: InjectionConfig, seed: int
) -> list[Injection]:
    """Draw synthetic signals that fill the period-depth grid evenly.

    Period and depth are log-uniform inside a cell. Duration and phase are
    uniform. The star is drawn at random with equal probability.

    Parameters
    ----------
    start_times : dict of int to float
        First cadence of each star, BTJD days.
    settings : InjectionConfig
        Grid edges (days, ppm), duration range (hours) and counts.
    seed : int
        Seed of the random generator.

    Returns
    -------
    list of Injection
        Signals to inject.
    """
    rng = np.random.default_rng(seed)
    tic_ids = sorted(start_times)
    log_period = np.log(settings.period_edges_days)
    log_depth = np.log(settings.depth_edges_ppm)
    low, high = np.asarray(settings.duration_range_hours) / HOURS_PER_DAY
    injections = []
    for i in range(log_period.size - 1):
        for j in range(log_depth.size - 1):
            for _ in range(settings.n_per_cell):
                tic_id = int(rng.choice(tic_ids))
                period = float(np.exp(rng.uniform(log_period[i], log_period[i + 1])))
                depth = float(np.exp(rng.uniform(log_depth[j], log_depth[j + 1])))
                duration = min(rng.uniform(low, high), settings.max_duty_cycle * period)
                t0 = start_times[tic_id] + rng.uniform(0, period)
                signal = Ephemeris(period, float(t0), float(duration))
                injections.append(Injection(tic_id, signal, depth, i, j))
    return injections


def recover_injection(
    sectors: Sequence[SectorLightCurve], injection: Injection, config: Config
) -> dict[str, object]:
    """Inject one signal, run the full search and test the recovery.

    Only the strongest signal is examined. Recovery requires the injected period
    (ratio 1) and epoch within the cross-match tolerances.

    Parameters
    ----------
    sectors : sequence of SectorLightCurve
        Light curves without the signals already detected.
    injection : Injection
        Synthetic signal.
    config : Config
        Analysis configuration.

    Returns
    -------
    dict
        Injected parameters (days, BTJD, ppm), recovered values and flags.
    """
    search = replace(config.search, max_signals_per_target=1)
    injected = inject_transits(sectors, injection, config.injection.ingress_fraction)
    found = search_target(injected, config.preprocess, search)
    row: dict[str, object] = {
        "tic_id": injection.tic_id,
        "period_days": injection.ephemeris.period,
        "t0_btjd": injection.ephemeris.t0,
        "duration_days": injection.ephemeris.duration,
        "depth_ppm": injection.depth_ppm,
        "period_bin": injection.period_bin,
        "depth_bin": injection.depth_bin,
        "detected": bool(found),
        "recovered": False,
        "recovered_harmonic": False,
        "found_period_days": None,
        "found_depth_ppm": None,
        "found_snr": None,
        "found_sde": None,
    }
    if found:
        best = found[0]
        match = match_ephemeris(best.ephemeris, injection.ephemeris, config.crossmatch)
        row |= {
            "recovered": match.is_match and match.period_ratio == 1.0,
            "recovered_harmonic": match.is_match and match.period_ratio != 1.0,
            "found_period_days": best.ephemeris.period,
            "found_depth_ppm": best.depth_ppm,
            "found_snr": best.snr,
            "found_sde": best.sde,
        }
    return row


def run_injections(
    light_curves: dict[int, list[SectorLightCurve]], config: Config
) -> pd.DataFrame:
    """Run every injection in parallel.

    Parameters
    ----------
    light_curves : dict of int to list of SectorLightCurve
        Light curves of each star without the signals already detected.
    config : Config
        Analysis configuration, including the seed.

    Returns
    -------
    pandas.DataFrame
        One row per injection, with the seed used.
    """
    starts = {
        tic: min(float(sector.time[0]) for sector in sectors)
        for tic, sectors in light_curves.items()
    }
    injections = draw_injections(starts, config.injection, config.random_seed)
    with ProcessPoolExecutor(config.search.n_workers) as pool:
        jobs = [
            pool.submit(recover_injection, light_curves[item.tic_id], item, config)
            for item in injections
        ]
        table = pd.DataFrame([job.result() for job in jobs])
    table["random_seed"] = config.random_seed
    return table


def wilson_interval(successes: int, trials: int, z: float) -> tuple[float, float]:
    """Compute the Wilson confidence interval of a fraction.

    Parameters
    ----------
    successes, trials : int
        Counts.
    z : float
        Normal quantile, for example 1.96 for 95 %.

    Returns
    -------
    tuple of float
        Lower and upper limits (dimensionless).
    """
    if trials <= 0:
        raise ValueError("At least one trial is required")
    fraction = successes / trials
    scale = 1 + z**2 / trials
    center = (fraction + z**2 / (2 * trials)) / scale
    half = z * np.sqrt(fraction * (1 - fraction) / trials + (z / (2 * trials)) ** 2)
    return float(center - half / scale), float(center + half / scale)


def summarize_completeness(
    recoveries: pd.DataFrame, settings: InjectionConfig
) -> pd.DataFrame:
    """Compute the recovered fraction in each period-depth cell.

    Parameters
    ----------
    recoveries : pandas.DataFrame
        Output of :func:`run_injections`.
    settings : InjectionConfig
        Grid edges (days, ppm) and confidence level.

    Returns
    -------
    pandas.DataFrame
        Cell limits, counts, completeness and confidence limits.
    """
    rows = []
    for (i, j), cell in recoveries.groupby(["period_bin", "depth_bin"]):
        recovered = int(cell["recovered"].sum())
        low, high = wilson_interval(recovered, len(cell), settings.confidence_z)
        rows.append(
            {
                "period_min_days": settings.period_edges_days[i],
                "period_max_days": settings.period_edges_days[i + 1],
                "depth_min_ppm": settings.depth_edges_ppm[j],
                "depth_max_ppm": settings.depth_edges_ppm[j + 1],
                "n_injected": len(cell),
                "n_recovered": recovered,
                "completeness": recovered / len(cell),
                "completeness_low": low,
                "completeness_high": high,
            }
        )
    return pd.DataFrame(rows)
