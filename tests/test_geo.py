"""Tests for aeromag_qc.geo. Each test checks a case where we know the right answer."""

import numpy as np
import pytest

from aeromag_qc.geo import haversine_km


def test_same_point_is_zero():
    assert haversine_km(47.6, -122.7, 47.6, -122.7) == 0


def test_one_degree_of_latitude():
    # One degree north-south is about 111.2 km anywhere on Earth.
    assert haversine_km(47.0, -122.7, 48.0, -122.7) == pytest.approx(111.2, abs=0.1)


def test_order_does_not_matter():
    a_to_b = haversine_km(47.0, -122.7, 47.5, -123.1)
    b_to_a = haversine_km(47.5, -123.1, 47.0, -122.7)
    assert a_to_b == pytest.approx(b_to_a)


def test_works_on_arrays():
    lats = np.array([47.0, 47.0])
    lons = np.array([-122.7, -122.7])
    result = haversine_km(lats, lons, lats + 1, lons)
    assert result.shape == (2,)
