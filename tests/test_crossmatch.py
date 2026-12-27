import pandas as pd
import pytest

from src.crossmatch import (
    KNOWN_TCE,
    KNOWN_TOI,
    NEW,
    best_match,
    classify_detection,
    match_ephemeris,
    shared_period_names,
    tce_ephemerides,
    toi_ephemerides,
)
from src.preprocess import Ephemeris

KNOWN = Ephemeris(4.0, 100.0, 0.1)


def test_match_requires_period_and_epoch(config):
    same = match_ephemeris(Ephemeris(4.001, 140.02, 0.1), KNOWN, config.crossmatch)
    assert same.is_match and same.period_ratio == 1.0
    assert same.epoch_offset == pytest.approx(0.02, abs=1e-6)
    shifted = match_ephemeris(Ephemeris(4.0, 102.0, 0.1), KNOWN, config.crossmatch)
    assert shifted.period_ratio == 1.0 and not shifted.is_match
    other = match_ephemeris(Ephemeris(4.5, 100.0, 0.1), KNOWN, config.crossmatch)
    assert other.period_ratio is None and not other.is_match


def test_match_accepts_harmonics(config):
    half = match_ephemeris(Ephemeris(2.0, 102.0, 0.1), KNOWN, config.crossmatch)
    double = match_ephemeris(Ephemeris(8.0, 104.0, 0.1), KNOWN, config.crossmatch)
    assert half.is_match and half.period_ratio == 0.5
    assert double.is_match and double.period_ratio == 2.0


def test_best_match_prefers_the_fundamental(config):
    catalog = [("double", Ephemeris(8.0, 100.0, 0.1)), ("same", KNOWN)]
    assert best_match(KNOWN, catalog, config.crossmatch)[0] == "same"
    assert best_match(Ephemeris(5.1, 0, 0.1), catalog, config.crossmatch) is None


def test_classification_order_and_shared_period(config):
    detected = Ephemeris(4.0, 100.0, 0.1)
    named = [("x", KNOWN)]
    settings = config.crossmatch
    result = classify_detection(detected, named, named, settings)
    assert result["classification"] == KNOWN_TOI
    assert classify_detection(detected, [], named, settings)["classification"] == (
        KNOWN_TCE
    )
    secondary = Ephemeris(4.0, 102.0, 0.1)
    result = classify_detection(secondary, named, [], settings)
    assert result["classification"] == NEW
    assert result["same_period_other_epoch"] == "x"
    assert shared_period_names(secondary, named, settings) == ["x"]


def test_toi_ephemerides_convert_units_and_skip_single_transits():
    table = pd.DataFrame(
        {
            "TIC ID": [1, 1, 2],
            "TOI": ["9.01", "9.02", "8.01"],
            "Period (days)": [4.0, 0.0, 3.0],
            "Epoch (BJD)": [2457100.0] * 3,
            "Duration (hours)": [2.4] * 3,
        }
    )
    [(name, ephemeris)] = toi_ephemerides(table, 1)
    assert name == "TOI-9.01"
    assert ephemeris == Ephemeris(4.0, 100.0, pytest.approx(0.1))


def test_tce_ephemerides():
    table = pd.DataFrame(
        {
            "ticid": [1, 2],
            "tceid": ["1-01", "2-01"],
            "search": ["s0001-s0001"] * 2,
            "tce_period": [4.0, 5.0],
            "tce_time0bt": [100.0, 50.0],
            "tce_duration": [2.4, 1.0],
        }
    )
    [(name, ephemeris)] = tce_ephemerides(table, 1)
    assert name == "1-01 (s0001-s0001)"
    assert ephemeris.t0 == 100.0
