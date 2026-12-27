from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.preprocess import Ephemeris, SectorLightCurve

ROOT = Path(__file__).parents[1]
CADENCE_DAYS = 10.0 / 1440.0


@pytest.fixture(scope="session")
def config():
    """Production settings with a smaller grid, so the tests stay fast."""
    full = load_config(ROOT / "config" / "search.yml", profile="production")
    search = replace(full.search, period_min_days=1.0, period_max_days=6.0, n_workers=1)
    return replace(full, search=search)


@pytest.fixture(scope="session")
def signal():
    return Ephemeris(period=3.217, t0=1001.3, duration=0.12)


def make_sectors(seed=1, noise=5e-4, starts=(1000.0, 1027.0)):
    """Two sectors of white noise plus a slow trend."""
    rng = np.random.default_rng(seed)
    sectors = []
    for number, start in enumerate(starts, start=1):
        time = np.arange(start, start + 25.0, CADENCE_DAYS)
        trend = 1 + 2e-3 * np.sin(2 * np.pi * time / 11.0)
        flux = trend + rng.normal(0, noise, time.size)
        sectors.append(SectorLightCurve(number, time, flux))
    return sectors


@pytest.fixture()
def quiet_sectors():
    return make_sectors()


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Fail any test that opens a network connection."""

    def refuse(*args, **kwargs):
        raise AssertionError("Tests must not use the network")

    monkeypatch.setattr("socket.socket.connect", refuse)
