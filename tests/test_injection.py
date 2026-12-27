from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.injection import (
    Injection,
    draw_injections,
    inject_transits,
    recover_injection,
    remove_signals,
    run_injections,
    summarize_completeness,
    trapezoid_transit,
    wilson_interval,
)
from src.preprocess import in_transit


def test_trapezoid_depth_and_edges(signal):
    offsets = signal.t0 + np.array([0.0, 0.04, 0.0601, 1.0])
    model = trapezoid_transit(offsets, signal, 1000.0, 0.15)
    np.testing.assert_allclose(model, [0.999, 0.999, 1.0, 1.0])
    with pytest.raises(ValueError, match="Ingress"):
        trapezoid_transit(offsets, signal, 1000.0, 0.9)


def test_inject_does_not_change_the_input(quiet_sectors, signal):
    before = quiet_sectors[0].flux.copy()
    injected = inject_transits(quiet_sectors, Injection(1, signal, 1e4, 0, 0), 0.15)
    np.testing.assert_array_equal(quiet_sectors[0].flux, before)
    assert injected[0].flux.min() < before.min()


def test_remove_signals_deletes_transits(quiet_sectors, signal):
    cleaned = remove_signals(quiet_sectors, [signal], 1.0)
    assert not in_transit(cleaned[0].time, signal).any()


def test_draw_injections_is_seeded_and_fills_cells(config):
    first = draw_injections({1: 0.0, 2: 10.0}, config.injection, 5)
    assert first == draw_injections({1: 0.0, 2: 10.0}, config.injection, 5)
    assert first != draw_injections({1: 0.0, 2: 10.0}, config.injection, 6)
    cells = pd.Series([(i.period_bin, i.depth_bin) for i in first]).value_counts()
    assert (cells == config.injection.n_per_cell).all() and len(cells) == 20
    limit = config.injection.max_duty_cycle + 1e-9
    assert all(i.ephemeris.duration <= limit * i.ephemeris.period for i in first)


def test_injection_recovery_deep_found_shallow_missed(quiet_sectors, signal, config):
    deep = recover_injection(quiet_sectors, Injection(1, signal, 2000.0, 0, 0), config)
    shallow = recover_injection(quiet_sectors, Injection(1, signal, 5.0, 0, 0), config)
    assert deep["recovered"] is True
    assert deep["found_depth_ppm"] == pytest.approx(2000, rel=0.25)
    assert shallow["recovered"] is False


def test_run_injections_returns_one_row_each(quiet_sectors, config):
    small = replace(
        config.injection,
        period_edges_days=[2.0, 4.0],
        depth_edges_ppm=[3000, 4000],
        n_per_cell=2,
    )
    table = run_injections({1: quiet_sectors}, replace(config, injection=small))
    assert len(table) == 2 and table["recovered"].all()
    assert (table["random_seed"] == config.random_seed).all()


def test_wilson_interval():
    low, high = wilson_interval(5, 10, 1.96)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    with pytest.raises(ValueError, match="trial"):
        wilson_interval(0, 0, 1.96)


def test_summarize_completeness(config):
    table = pd.DataFrame(
        {"period_bin": [0, 0], "depth_bin": [1, 1], "recovered": [True, False]}
    )
    [row] = summarize_completeness(table, config.injection).to_dict("records")
    assert row["completeness"] == 0.5 and row["n_injected"] == 2
    assert row["depth_min_ppm"] == 200 and row["period_max_days"] == 1.5
