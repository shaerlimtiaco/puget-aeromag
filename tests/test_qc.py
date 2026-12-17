"""Tests for aeromag_qc.qc, built on tiny made-up flight lines."""

import numpy as np
import pandas as pd
import pytest

from aeromag_qc.qc import flag_gaps, neighbor_distances


def make_line(line_no, lats, lon=-122.7):
    """A fake north-south flight line: one reading per latitude."""
    return pd.DataFrame({"line_no": line_no, "fiducial": range(len(lats)), "lat": lats, "lon": lon})


def test_first_reading_of_each_line_has_no_distance():
    df = pd.concat([make_line(1, [47.0, 47.01]), make_line(2, [47.0, 47.01])])
    out = neighbor_distances(df)
    firsts = out.groupby("line_no").head(1)
    assert firsts["dist_km"].isna().all()


def test_distance_between_neighbors():
    out = neighbor_distances(make_line(1, [47.0, 47.01]))
    # 0.01 degree of latitude is about 1.11 km
    assert out["dist_km"].iloc[1] == pytest.approx(1.11, abs=0.01)


def test_sorts_by_fiducial_before_measuring():
    df = make_line(1, [47.0, 47.01, 47.02])
    shuffled = df.iloc[[2, 0, 1]]
    out = neighbor_distances(shuffled)
    assert list(out["fiducial"]) == [0, 1, 2]


def test_finds_the_one_gap():
    # Readings every 0.01 degree, then a 0.1 degree jump at the 5th reading.
    lats = [47.00, 47.01, 47.02, 47.03, 47.13, 47.14]
    out = neighbor_distances(make_line(1, lats))
    is_gap, spacing = flag_gaps(out["dist_km"])
    assert spacing == pytest.approx(1.11, abs=0.01)
    assert list(np.flatnonzero(is_gap)) == [4]


def test_line_boundaries_are_not_gaps():
    # Two lines far apart: the jump between them must not count as a gap.
    df = pd.concat(
        [
            make_line(1, [47.0, 47.01, 47.02], lon=-122.7),
            make_line(2, [48.0, 48.01, 48.02], lon=-123.5),
        ]
    )
    out = neighbor_distances(df)
    is_gap, _ = flag_gaps(out["dist_km"])
    assert not is_gap.any()
