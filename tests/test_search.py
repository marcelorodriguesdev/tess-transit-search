from dataclasses import replace

import numpy as np
import pytest

from src.injection import Injection, inject_transits
from src.preprocess import Ephemeris, prepare_light_curve
from src.search import (
    Detection,
    TransitDepths,
    build_period_grid,
    compute_sde,
    evaluate_signal,
    find_best_signal,
    measure_transits,
    noise_at_duration,
    passes_thresholds,
    search_iteratively,
    search_target,
    weighted_depth,
)

BIN_DAYS = 10 / 1440


@pytest.fixture()
def prepared(quiet_sectors, signal, config):
    injected = inject_transits(quiet_sectors, Injection(1, signal, 2000.0, 0, 0), 0.15)
    return prepare_light_curve(injected, [signal], config.preprocess)


def test_period_grid_limits_transit_drift(config):
    grid = build_period_grid(100.0, config.search)
    assert grid[0] == pytest.approx(1.0) and grid[-1] == pytest.approx(6.0)
    drift = np.diff(grid) / grid[:-1] * 100.0
    limit = config.search.grid_duration_days / config.search.grid_oversampling
    assert drift.max() <= limit * 1.01
    with pytest.raises(ValueError, match="positive"):
        build_period_grid(0.0, config.search)


def test_sde_highlights_a_peak():
    power = np.random.default_rng(0).normal(5, 1, 5000) + np.linspace(0, 20, 5000)
    power[2500] += 30
    sde = compute_sde(power, 501)
    assert np.argmax(sde) == 2500 and sde[2500] > 15
    with pytest.raises(ValueError, match="constant"):
        compute_sde(np.ones(10), 3)


def test_find_best_signal_recovers_period(prepared, signal, config):
    ephemeris, sde = find_best_signal(*prepared, config.search)
    assert ephemeris.period == pytest.approx(signal.period, rel=1e-3)
    assert sde > config.search.sde_threshold


def test_noise_at_duration_follows_white_noise(signal):
    time = np.arange(0, 200, BIN_DAYS)
    flux = 1 + np.random.default_rng(0).normal(0, 1e-3, time.size)
    expected = 1000 / np.sqrt(signal.duration / BIN_DAYS)
    noise = noise_at_duration(time, flux, signal, 1.5)
    assert noise == pytest.approx(expected, rel=0.15)


def test_measure_transits_and_evaluate(prepared, signal, config):
    depths = measure_transits(*prepared, signal, BIN_DAYS, 1.5, config.search)
    assert 12 <= depths.depth.size <= 17
    result = evaluate_signal(*prepared, signal, 9.0, config.preprocess, config.search)
    assert result.depth_ppm == pytest.approx(1750, rel=0.15)
    assert result.n_transits == depths.depth.size
    assert result.snr > 20


def test_evaluate_without_transits_returns_zero(config):
    time = np.arange(0, 10, BIN_DAYS)
    flux = 1 + np.random.default_rng(0).normal(0, 1e-3, time.size)
    gap = Ephemeris(50.0, 30.0, 0.1)
    result = evaluate_signal(time, flux, gap, 9.0, config.preprocess, config.search)
    assert (result.n_transits, result.snr) == (0, 0.0)


def test_weighted_depth():
    depths = TransitDepths(np.arange(2), np.array([100.0, 300.0]), np.array([1.0, 1.0]))
    assert weighted_depth(depths) == pytest.approx((200.0, np.sqrt(0.5)))
    with pytest.raises(ValueError, match="No transit"):
        weighted_depth(TransitDepths(np.array([]), np.array([]), np.array([])))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"sde": 1.0}, False),
        ({"snr": 1.0}, False),
        ({"n_transits": 1}, False),
    ],
)
def test_passes_thresholds(change, expected, signal, config):
    strong = Detection(signal, 500.0, 20.0, 20.0, 5)
    assert passes_thresholds(replace(strong, **change), config.search) is expected


def test_search_iteratively_removes_each_signal(prepared, signal, config):
    found = search_iteratively(*prepared, config.preprocess, config.search)
    assert found[0].ephemeris.period == pytest.approx(signal.period, rel=1e-3)
    assert len(found) == 1


def test_search_target_finds_nothing_in_noise(quiet_sectors, config):
    assert search_target(quiet_sectors, config.preprocess, config.search) == []
