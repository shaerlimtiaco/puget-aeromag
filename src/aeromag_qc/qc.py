"""Quality-control checks for flight-line data."""

import numpy as np
import pandas as pd

from aeromag_qc.geo import haversine_km


def neighbor_distances(df, line_col="line_no", order_col="fiducial",
                       lat_col="lat", lon_col="lon"):
    """Return a copy of df, sorted along each line, with a dist_km column.

    dist_km is the distance from each reading to the previous reading on the
    same line. The first reading of every line has no previous reading, so its
    dist_km is NaN.
    """
    out = df.sort_values([line_col, order_col]).reset_index(drop=True)
    g = out.groupby(line_col)
    out["dist_km"] = haversine_km(g[lat_col].shift(), g[lon_col].shift(),
                                  out[lat_col], out[lon_col])
    return out


def flag_gaps(dist_km, factor=3.0):
    """Flag readings that sit more than `factor` times the normal spacing
    from the previous reading.

    Returns (is_gap, spacing): a boolean Series and the normal spacing in km
    (the median distance). NaN distances (first reading of a line) are never gaps.
    """
    spacing = float(np.nanmedian(dist_km))
    is_gap = pd.Series(dist_km).gt(factor * spacing)
    return is_gap, spacing
