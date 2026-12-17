"""Tests for classify_lines and crossovers, on a small fake survey.

The fake survey: 5 north-south lines and 2 east-west tie lines over a smooth
made-up magnetic field. Because we build the field ourselves, we know exactly
what every crossing should read.
"""

import numpy as np
import pandas as pd
import pytest

from aeromag_qc.qc import classify_lines, crossovers

NS_LONS = [-122.90, -122.85, -122.80, -122.75, -122.70]
TIE_LATS = [47.30, 47.60]


def field(lat, lon):
    """A smooth made-up field: a gentle slope plus a broad bump."""
    return 100 * (lat - 47) + 300 * np.exp(-((lat - 47.5) ** 2 + (lon + 122.8) ** 2) / 0.02)


def make_survey(tie_offset=0.0, drop_ns_near=None):
    """Build the fake survey. tie_offset is added to every tie-line reading."""
    rows = []
    for i, lon in enumerate(NS_LONS, start=1):
        for lat in np.arange(47.0, 48.0, 0.005):
            if drop_ns_near is not None and abs(lat - drop_ns_near) < 0.02 and i == 3:
                continue  # punch a gap in line 3
            rows.append({"line_no": i, "lat": lat, "lon": lon, "residual": field(lat, lon)})
    for j, lat in enumerate(TIE_LATS, start=1001):
        for lon in np.arange(-122.95, -122.65, 0.005):
            rows.append(
                {"line_no": j, "lat": lat, "lon": lon, "residual": field(lat, lon) + tie_offset}
            )
    return pd.DataFrame(rows)


def test_classify_lines():
    runs = classify_lines(make_survey())
    assert (runs.loc[[1, 2, 3, 4, 5]] == "north-south").all()
    assert (runs.loc[[1001, 1002]] == "east-west").all()


def test_every_crossing_is_found():
    x = crossovers(make_survey())
    assert len(x) == len(NS_LONS) * len(TIE_LATS)  # 5 lines x 2 ties = 10


def test_no_offset_means_no_difference():
    x = crossovers(make_survey())
    assert x["difference"].abs().max() < 0.5


def test_planted_offset_is_measured():
    # Tie lines read 20 nT high, so line - tie should be -20 at every crossing.
    x = crossovers(make_survey(tie_offset=20.0))
    assert x["difference"].median() == pytest.approx(-20.0, abs=0.5)
    assert x.groupby("tie_line")["difference"].median().round().eq(-20).all()


def test_crossing_inside_a_gap_is_skipped():
    # Remove line 3's readings near tie line 1002 (lat 47.60).
    x = crossovers(make_survey(drop_ns_near=47.60))
    assert len(x) == 9
    assert not ((x["line_no"] == 3) & (x["tie_line"] == 1002)).any()
