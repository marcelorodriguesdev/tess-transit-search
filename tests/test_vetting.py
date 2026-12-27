import numpy as np
import pytest

from src.preprocess import Ephemeris
from src.search import TransitDepths
from src.vetting import (
    FAIL,
    FOLLOW_UP,
    NOT_AVAILABLE,
    PASS,
    REJECTED,
    CheckResult,
    assign_status,
    check_duration,
    check_odd_even,
    check_per_transit_snr,
    check_secondary,
    check_transit_count,
    fold_light_curve,
    judge,
    longest_duration,
    run_checks,
)

EMPTY = TransitDepths(np.array([], int), np.array([]), np.array([]))


def depths(values, error=10.0):
    values = np.asarray(values, float)
    return TransitDepths(np.arange(values.size), values, np.full(values.size, error))


def test_judge_marks_missing_values():
    assert judge("a", float("nan"), True, "").status == NOT_AVAILABLE
    assert judge("a", 1.0, True, "").status == PASS
    assert judge("a", 1.0, False, "").status == FAIL


def test_odd_even():
    assert check_odd_even(depths([500, 500, 505, 498]), 3).status == PASS
    assert check_odd_even(depths([500, 900, 500, 900]), 3).status == FAIL
    assert check_odd_even(depths([500]), 3).status == NOT_AVAILABLE


def test_secondary():
    assert check_secondary(depths([1, -2, 3]), 3).status == PASS
    assert check_secondary(depths([200, 210]), 3).status == FAIL
    assert check_secondary(EMPTY, 3).status == NOT_AVAILABLE


def test_transit_count():
    assert check_transit_count(depths([1, 1, 1]), 3).status == PASS
    assert check_transit_count(EMPTY, 3).status == FAIL


def test_longest_duration_matches_earth_transit():
    assert longest_duration(365.25, 1.0, 1.0) * 24 == pytest.approx(13.0, abs=0.2)
    assert np.isnan(longest_duration(3.0, float("nan"), 1.0))


def test_duration():
    good = Ephemeris(365.25, 0.0, 12 / 24)
    long = Ephemeris(365.25, 0.0, 40 / 24)
    assert check_duration(good, 1.0, 1.0, 0.1, 1.5).status == PASS
    assert check_duration(long, 1.0, 1.0, 0.1, 1.5).status == FAIL
    unknown = check_duration(good, float("nan"), float("nan"), 0.1, 1.5)
    assert unknown.status == NOT_AVAILABLE


def test_per_transit_snr():
    assert check_per_transit_snr(depths([100, 100, 100]), 1, 0.5).status == PASS
    assert check_per_transit_snr(depths([900, 20, 20]), 1, 0.5).status == FAIL
    assert check_per_transit_snr(EMPTY, 1, 0.5).status == NOT_AVAILABLE


def test_assign_status():
    passed = CheckResult("a", PASS, 1.0, "")
    missing = CheckResult("b", NOT_AVAILABLE, float("nan"), "")
    failed = CheckResult("c", FAIL, 1.0, "")
    assert assign_status([passed, missing]) == FOLLOW_UP
    assert assign_status([passed, failed]) == REJECTED
    with pytest.raises(ValueError, match="at least one"):
        assign_status([])


def test_run_checks_and_fold_on_synthetic_eclipsing_binary(config):
    rng = np.random.default_rng(3)
    time = np.arange(0, 50, 10 / 1440)
    signal = Ephemeris(4.0, 1.0, 0.15)
    phase = (time - 1.0) % 4.0
    flux = 1 + rng.normal(0, 1e-4, time.size)
    flux[(phase < 0.075) | (phase > 3.925)] -= 4e-3
    flux[np.abs(phase - 2.0) < 0.075] -= 2e-3
    checks = run_checks(
        time, flux, signal, (1.0, 1.0), 10 / 1440, 1.5, config.search, config.vetting
    )
    results = {check.name: check.status for check in checks}
    assert len(results) == 5
    assert results["secondary_eclipse"] == FAIL
    assert results["odd_even"] == PASS
    centers, ppm = fold_light_curve(time, flux, signal, 100)
    assert abs(centers[np.argmin(ppm)]) < 0.02
    assert ppm.min() == pytest.approx(-4000, rel=0.05)
