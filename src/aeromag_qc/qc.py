"""Quality-control checks for flight-line data."""

import numpy as np
import pandas as pd

from aeromag_qc.geo import haversine_km


def neighbor_distances(df, line_col="line_no", order_col="fiducial", lat_col="lat", lon_col="lon"):
    """Return a copy of df, sorted along each line, with a dist_km column.

    dist_km is the distance from each reading to the previous reading on the
    same line. The first reading of every line has no previous reading, so its
    dist_km is NaN.
    """
    out = df.sort_values([line_col, order_col]).reset_index(drop=True)
    g = out.groupby(line_col)
    out["dist_km"] = haversine_km(
        g[lat_col].shift(), g[lon_col].shift(), out[lat_col], out[lon_col]
    )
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


def classify_lines(df, line_col="line_no", lat_col="lat", lon_col="lon"):
    """Label each line "north-south" or "east-west" by which way it stretches farther.

    Returns a Series indexed by line number.
    """
    lat0 = np.radians(df[lat_col].mean())
    km_lat, km_lon = 110.57, 111.32 * np.cos(lat0)
    ext = df.groupby(line_col).agg(
        lat_min=(lat_col, "min"),
        lat_max=(lat_col, "max"),
        lon_min=(lon_col, "min"),
        lon_max=(lon_col, "max"),
    )
    ns_km = (ext["lat_max"] - ext["lat_min"]) * km_lat
    ew_km = (ext["lon_max"] - ext["lon_min"]) * km_lon
    return pd.Series(
        np.where(ew_km > ns_km, "east-west", "north-south"), index=ext.index, name="runs"
    )


def crossovers(
    df,
    value_col="residual",
    line_col="line_no",
    lat_col="lat",
    lon_col="lon",
    max_gap_km=1.0,
    steep_nT_per_km=50.0,
):
    """Compare values wherever an east-west tie line crosses a north-south line.

    For each crossing, finds the true crossing point from both lines' actual
    paths, reads each line's value there by interpolation, and reports
    difference = line_value - tie_value. Crossings that fall in a gap of more
    than max_gap_km on either line are skipped. Also reports how steep the field
    is along the north-south line at the crossing (nT per km).
    """
    lat0 = np.radians(df[lat_col].mean())
    km_lat, km_lon = 110.57, 111.32 * np.cos(lat0)
    runs = classify_lines(df, line_col, lat_col, lon_col)
    tie_ids = runs.index[runs == "east-west"]
    is_tie = df[line_col].isin(tie_ids)

    rows = []
    for t, tie in df[is_tie].groupby(line_col):
        tie = tie.sort_values(lon_col)
        for n, ns in df[~is_tie].groupby(line_col):
            ns = ns.sort_values(lat_col)
            # First guess, then refine using each line's real path.
            cross_lon = ns[lon_col].mean()
            if not tie[lon_col].min() <= cross_lon <= tie[lon_col].max():
                continue
            cross_lat = np.interp(cross_lon, tie[lon_col], tie[lat_col])
            if not ns[lat_col].min() <= cross_lat <= ns[lat_col].max():
                continue
            cross_lon = np.interp(cross_lat, ns[lat_col], ns[lon_col])
            cross_lat = np.interp(cross_lon, tie[lon_col], tie[lat_col])
            # Skip crossings that land in a gap on either line.
            if (ns[lat_col] - cross_lat).abs().min() * km_lat > max_gap_km:
                continue
            if (tie[lon_col] - cross_lon).abs().min() * km_lon > max_gap_km:
                continue
            ns_val = np.interp(cross_lat, ns[lat_col], ns[value_col])
            tie_val = np.interp(cross_lon, tie[lon_col], tie[value_col])
            d = 1.0 / km_lat  # 1 km in degrees of latitude
            steep = (
                abs(
                    np.interp(cross_lat + d, ns[lat_col], ns[value_col])
                    - np.interp(cross_lat - d, ns[lat_col], ns[value_col])
                )
                / 2.0
            )
            rows.append(
                {
                    "tie_line": t,
                    "line_no": n,
                    "lat": cross_lat,
                    "lon": cross_lon,
                    "line_value": ns_val,
                    "tie_value": tie_val,
                    "difference": ns_val - tie_val,
                    "steepness_nT_per_km": steep,
                }
            )

    out = pd.DataFrame(
        rows,
        columns=[
            "tie_line",
            "line_no",
            "lat",
            "lon",
            "line_value",
            "tie_value",
            "difference",
            "steepness_nT_per_km",
        ],
    )
    out["steep"] = out["steepness_nT_per_km"] > steep_nT_per_km
    return out
