"""Load and validate the analysis configuration."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

PROFILE_VARIABLE = "TESS_SEARCH_PROFILE"
PRODUCTION_PROFILE = "production"


@dataclass(frozen=True)
class SelectionConfig:
    """Target selection rule (magnitudes, sector counts, cadence in seconds)."""

    tess_mag_max: float
    min_spoc_sectors: int
    max_spoc_sectors: int
    cadence_s: int
    n_targets: int


@dataclass(frozen=True)
class DownloadConfig:
    """Archive endpoints and download settings (cadence and timeout in seconds)."""

    mission: str
    author: str
    flux_column: str
    search_cadence_s: int
    max_workers: int
    tce_max_workers: int
    timeout_s: float
    attempts: int
    retry_wait_s: float
    toi_url: str
    tce_index_url: str
    archive_root_url: str


@dataclass(frozen=True)
class PreprocessConfig:
    """Cleaning and detrending settings (days, minutes, sigma)."""

    flatten_window_days: float
    flatten_polyorder: int
    flatten_niters: int
    flatten_sigma: float
    gap_days: float
    edge_trim_days: float
    outlier_sigma_upper: float
    bin_minutes: float
    mask_width_factor: float


@dataclass(frozen=True)
class SearchConfig:
    """Box Least Squares grid and detection thresholds (days, hours)."""

    period_min_days: float
    period_max_days: float
    durations_hours: list[float]
    grid_duration_days: float
    grid_oversampling: float
    bls_phase_oversample: int
    refine_half_width_steps: int
    refine_points: int
    sde_trend_window: int
    sde_threshold: float
    snr_threshold: float
    min_transits: int
    max_signals_per_target: int
    min_transit_coverage: float
    baseline_width_durations: float
    n_workers: int


@dataclass(frozen=True)
class CrossmatchConfig:
    """Ephemeris tolerances (relative period, epoch in transit durations)."""

    period_tolerance_relative: float
    epoch_tolerance_durations: float
    period_ratios: list[float]


@dataclass(frozen=True)
class InjectionConfig:
    """Injection-recovery settings (days, ppm, hours)."""

    period_edges_days: list[float]
    depth_edges_ppm: list[float]
    duration_range_hours: list[float]
    max_duty_cycle: float
    ingress_fraction: float
    n_per_cell: int
    confidence_z: float
    detection_limit_completeness: float


@dataclass(frozen=True)
class VettingConfig:
    """Limits for the vetting checks (sigma, counts, dimensionless ratios)."""

    odd_even_max_sigma: float
    secondary_max_sigma: float
    secondary_phase: float
    min_transits: int
    duration_ratio_min: float
    duration_ratio_max: float
    per_transit_snr_min_median: float
    max_single_transit_share: float
    folded_bins: int
    variability_duty_cycle: float


@dataclass(frozen=True)
class Config:
    """Complete analysis configuration."""

    random_seed: int
    profile: str
    selection: SelectionConfig
    download: DownloadConfig
    preprocess: PreprocessConfig
    search: SearchConfig
    crossmatch: CrossmatchConfig
    injection: InjectionConfig
    vetting: VettingConfig


SECTIONS = {
    "selection": SelectionConfig,
    "download": DownloadConfig,
    "preprocess": PreprocessConfig,
    "search": SearchConfig,
    "crossmatch": CrossmatchConfig,
    "injection": InjectionConfig,
    "vetting": VettingConfig,
}


def build_section(name: str, values: Mapping[str, Any]) -> Any:  # noqa: ANN401
    """Create one configuration section and reject missing or unknown keys.

    Parameters
    ----------
    name : str
        Section name in ``config/search.yml``.
    values : Mapping[str, Any]
        Key-value pairs of the section.

    Returns
    -------
    Any
        Instance of the dataclass registered for the section.
    """
    section_type = SECTIONS[name]
    expected = {field.name for field in fields(section_type)}
    if expected != set(values):
        missing = sorted(expected - set(values))
        unknown = sorted(set(values) - expected)
        raise ValueError(f"Section '{name}': missing {missing}, unknown {unknown}")
    return section_type(**values)


def load_config(path: Path, profile: str | None = None) -> Config:
    """Read the YAML configuration and apply an optional profile.

    Parameters
    ----------
    path : Path
        Location of ``search.yml``.
    profile : str or None
        Profile name. ``None`` reads the ``TESS_SEARCH_PROFILE`` environment
        variable, which defaults to ``production`` (no overrides).

    Returns
    -------
    Config
        Validated configuration.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    name = profile or os.environ.get(PROFILE_VARIABLE, PRODUCTION_PROFILE)
    if name == PRODUCTION_PROFILE:
        overrides: dict[str, Any] = {}
    elif name in raw["profiles"]:
        overrides = raw["profiles"][name]
    else:
        raise ValueError(f"Unknown profile '{name}' in {PROFILE_VARIABLE}")
    sections = {
        key: build_section(key, {**raw[key], **overrides.get(key, {})})
        for key in SECTIONS
    }
    return Config(random_seed=raw["random_seed"], profile=name, **sections)
