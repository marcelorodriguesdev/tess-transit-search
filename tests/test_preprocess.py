from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits

from src.injection import Injection, inject_transits
from src.preprocess import (
    Ephemeris,
    bin_flux,
    clean_sector,
    detrend_sector,
    in_transit,
    interior_cadences,
    load_sector,
    mask_signals,
    prepare_light_curve,
    robust_sigma,
)


def test_robust_sigma_ignores_outliers():
    values = np.random.default_rng(0).normal(0, 2, 5000)
    values[:20] = 1e6
    assert robust_sigma(values) == pytest.approx(2, rel=0.05)


def test_clean_sector_filters_and_normalizes():
    curve = clean_sector(
        np.arange(5.0),
        np.array([10.0, np.nan, 20.0, 30.0, 999.0]),
        np.array([0, 0, 0, 0, 8]),
        7,
    )
    np.testing.assert_allclose(curve.flux, [0.5, 1.0, 1.5])
    with pytest.raises(ValueError, match="no finite cadence"):
        clean_sector(np.arange(2.0), np.ones(2), np.ones(2), 7)


def test_load_sector_reads_pdcsap_and_quality(tmp_path):
    n = 50
    columns = [
        fits.Column(
            "TIME", "D", array=np.arange(n) * 0.01 + 1500, unit="BJD - 2457000"
        ),
        fits.Column("SAP_FLUX", "E", array=np.full(n, 5.0), unit="e-/s"),
        fits.Column("PDCSAP_FLUX", "E", array=np.full(n, 100.0), unit="e-/s"),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=np.ones(n), unit="e-/s"),
        fits.Column("QUALITY", "J", array=np.r_[np.zeros(n - 1), 128]),
    ]
    primary = fits.PrimaryHDU()
    primary.header["TELESCOP"] = "TESS"
    primary.header["CREATOR"] = "LightCurveExporterPipelineModule"
    primary.header["ORIGIN"] = "NASA/Ames"
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    path = tmp_path / "tess_lc.fits"
    fits.HDUList([primary, table]).writeto(path)
    curve = load_sector(path, 3, "pdcsap_flux")
    assert curve.sector == 3
    assert curve.time.size == n - 1
    np.testing.assert_allclose(curve.flux, 1.0)


def test_in_transit_and_mask_signals():
    time = np.array([0.0, 0.04, 0.06, 1.0, 1.5])
    first = Ephemeris(1.0, 0.0, 0.1)
    np.testing.assert_array_equal(in_transit(time, first), [1, 1, 0, 1, 0])
    both = mask_signals(time, [first, Ephemeris(9.0, 1.5, 0.1)], 1.0)
    np.testing.assert_array_equal(both, [1, 1, 0, 1, 1])
    assert not mask_signals(time, [], 1.0).any()


def test_interior_cadences_trims_every_segment():
    time = np.r_[np.arange(0, 2, 0.1), np.arange(5, 7, 0.1)]
    keep = interior_cadences(time, gap_days=0.5, trim_days=0.25)
    assert not keep[0] and not keep[19] and not keep[20] and not keep[-1]
    assert keep[10] and keep[30]


def test_detrend_with_mask_preserves_depth(quiet_sectors, signal, config):
    injected = inject_transits(quiet_sectors, Injection(1, signal, 5000.0, 0, 0), 0.15)
    flat = detrend_sector(injected[0], [signal], config.preprocess)
    core = in_transit(flat.time, signal, 0.5)
    out = ~in_transit(flat.time, signal, 1.5)
    assert np.median(flat.flux[out]) == pytest.approx(1, abs=1e-4)
    assert 1 - np.mean(flat.flux[core]) == pytest.approx(5e-3, rel=0.05)


def test_detrend_clips_only_upward_outliers(quiet_sectors, config):
    flux = quiet_sectors[0].flux.copy()
    flux[1000] += 0.05
    flux[2000] -= 0.05
    curve = replace(quiet_sectors[0], flux=flux)
    flat = detrend_sector(curve, [], config.preprocess)
    assert curve.time[1000] not in flat.time
    assert curve.time[2000] in flat.time


def test_bin_flux_averages():
    time, flux = bin_flux(np.array([0.1, 0.2, 5.1]), np.array([1.0, 3.0, 7.0]), 1.0)
    np.testing.assert_allclose(time, [0.15, 5.1])
    np.testing.assert_allclose(flux, [2.0, 7.0])


def test_prepare_light_curve_joins_sorted_sectors(quiet_sectors, config):
    time, flux = prepare_light_curve(quiet_sectors[::-1], [], config.preprocess)
    assert np.all(np.diff(time) > 0)
    assert time[0] < 1001 and time[-1] > 1050
    assert np.median(flux) == pytest.approx(1, abs=1e-4)
    with pytest.raises(ValueError, match="At least one sector"):
        prepare_light_curve([], [], config.preprocess)
