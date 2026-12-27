from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.monitor import (
    build_manifest,
    diff_detections,
    find_new_sectors,
    read_manifest,
    replace_targets,
    write_manifest,
)

SAMPLE = Path(__file__).parent / "data_manifest.json"


def detections(rows):
    return pd.DataFrame(rows, columns=["tic_id", "period_days", "classification"])


def test_find_new_sectors_compares_with_the_manifest():
    archive = {111: [1, 2, 30], 222: [5]}
    new = find_new_sectors(read_manifest(SAMPLE), lambda tic, _: archive[tic], 120)
    assert new == {111: [30]}


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "data" / "manifest.json"
    write_manifest(path, build_manifest({5: [3, 1]}, 120, date(2026, 1, 1)))
    assert read_manifest(path) == {5: [1, 3]}


def test_invalid_manifest_fails(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="targets"):
        read_manifest(path)


def test_replace_targets_keeps_other_stars():
    old = detections([(1, 2.0, "new"), (2, 3.0, "new")])
    fresh = detections([(1, 2.5, "new")])
    merged = replace_targets(old, fresh, [1])
    assert merged["period_days"].tolist() == [2.5, 3.0]
    assert replace_targets(old, detections([]), [1])["tic_id"].tolist() == [2]


def test_diff_detections():
    old = detections([(1, 2.0, "new"), (2, 3.0, "new")])
    fresh = detections([(1, 2.0001, "new"), (1, 7.0, "new")])
    diff = diff_detections(old, fresh, 0.005)
    assert diff[["change", "period_days"]].values.tolist() == [
        ["added", 7.0],
        ["removed", 3.0],
    ]
    assert diff_detections(old, old, 0.005).empty
