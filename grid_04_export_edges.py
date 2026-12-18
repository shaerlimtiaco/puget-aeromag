# Grid 4: turn the strongest magnetic edges into map lines (GeoJSON) that other
# tools, like the wa-quakes-api web map, can use.
#
# Method: the tilt angle is zero exactly at the edge of a magnetic body, so we trace
# the tilt = 0 contour lines. Then we keep only edges that are both
#   - strong:   horizontal gradient of at least MIN_GRADIENT nT/km along the line, and
#   - long:     at least MIN_LENGTH_KM long (shorter is below the survey's resolution).
import json

import contourpy
import numpy as np
import xarray as xr
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MIN_GRADIENT = 100.0  # nT/km
MIN_LENGTH_KM = 3.0   # about two flight-line spacings

edges = xr.open_dataset("data/edges_east.nc")
east = edges.easting.values
north = edges.northing.values
tilt = edges["tilt"].values
hgrad = edges["hgrad"].values
step = float(east[1] - east[0])

# 1. Trace every tilt = 0 line. Masked cells (no data) are left out.
gen = contourpy.contour_generator(east, north, np.ma.masked_invalid(tilt))
lines = gen.lines(0.0)
print(f"Tilt = 0 lines traced: {len(lines)}")


def gradient_at(points):
    """Horizontal gradient at each point of a line, from the nearest grid cell."""
    cols = np.clip(np.rint((points[:, 0] - east[0]) / step).astype(int), 0, len(east) - 1)
    rows = np.clip(np.rint((points[:, 1] - north[0]) / step).astype(int), 0, len(north) - 1)
    return hgrad[rows, cols]


def strong_runs(line):
    """Split a tilt = 0 line into the stretches where the edge is strong.

    A long tilt = 0 line can wrap all the way around a magnetic body, strong on
    one side and faint on another. Splitting keeps just the strong stretches.
    """
    strong = gradient_at(line) >= MIN_GRADIENT
    runs, start = [], None
    for i, ok in enumerate(np.append(strong, False)):  # the extra False closes the last run
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 2:
                runs.append(line[start:i])
            start = None
    return runs


# 2. Keep the strong, long stretches.
to_lonlat = Transformer.from_crs("EPSG:26910", "EPSG:4326", always_xy=True)
kept = []
for line in lines:
    for run in strong_runs(line):
        length_km = float(np.sum(np.hypot(*np.diff(run, axis=0).T))) / 1000
        if length_km < MIN_LENGTH_KM:
            continue
        grad = float(np.nanmean(gradient_at(run)))
        lon, lat = to_lonlat.transform(run[:, 0], run[:, 1])
        kept.append({
            "length_km": round(length_km, 1),
            "mean_gradient_nT_per_km": round(grad, 0),
            "mean_lat": round(float(np.mean(lat)), 4),
            "coords": [[round(x, 5), round(y, 5)] for x, y in zip(lon, lat)],
            "utm": run,
        })

kept.sort(key=lambda k: k["mean_gradient_nT_per_km"], reverse=True)
print(f"Kept (at least {MIN_GRADIENT:g} nT/km and {MIN_LENGTH_KM:g} km long): {len(kept)}")
for i, k in enumerate(kept, start=1):
    print(f"  edge {i}: {k['length_km']:5.1f} km long, "
          f"{k['mean_gradient_nT_per_km']:5.0f} nT/km, mean latitude {k['mean_lat']}")

# 3. Write GeoJSON (lon/lat, WGS84), the format web maps and PostGIS read.
features = [{
    "type": "Feature",
    "properties": {
        "edge_id": i,
        "length_km": k["length_km"],
        "mean_gradient_nT_per_km": k["mean_gradient_nT_per_km"],
        "method": "tilt angle = 0 on RTP grid, 1973 USGS aeromagnetic survey",
    },
    "geometry": {"type": "LineString", "coordinates": k["coords"]},
} for i, k in enumerate(kept, start=1)]
with open("data/magnetic_edges.geojson", "w") as f:
    json.dump({"type": "FeatureCollection", "features": features}, f)
print("\nSaved data/magnetic_edges.geojson")

# 4. Picture: tilt in the background, kept edges in black.
fig, ax = plt.subplots(figsize=(6, 9))
ax.pcolormesh(east / 1000, north / 1000, tilt, cmap="RdBu_r", vmin=-90, vmax=90, shading="auto")
for i, k in enumerate(kept, start=1):
    ax.plot(k["utm"][:, 0] / 1000, k["utm"][:, 1] / 1000, color="k", lw=2)
    ax.annotate(str(i), (k["utm"][0, 0] / 1000, k["utm"][0, 1] / 1000), fontsize=8)
ax.set_aspect("equal")
ax.set_title("Strong magnetic edges (black) on the tilt angle")
ax.set_xlabel("Easting (km)")
ax.set_ylabel("Northing (km)")
fig.savefig("magnetic_edges.png", dpi=150, bbox_inches="tight")
print("Saved magnetic_edges.png")
