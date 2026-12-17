# Grid 1: move the points to NAD83 / UTM meters, then turn them into a grid.
import numpy as np
import pandas as pd
import pyproj
import verde as vd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/WA_3036_qc.csv")

# ---- 1. Datum and projection --------------------------------------------
# NAD27 lon/lat (EPSG:4267) -> NAD83 / UTM zone 10N in meters (EPSG:26910).
# Let PROJ download the official NAD27->NAD83 shift grid if it isn't installed.
pyproj.network.set_network_enabled(True)
group = pyproj.transformer.TransformerGroup("EPSG:4267", "EPSG:26910", always_xy=True)
# Try the most accurate method first; if its shift grid can't be loaded,
# it returns infinity, so fall back to the next one and say so.
for i, best in enumerate(group.transformers):
    x, y = best.transform(df["lon"].values, df["lat"].values)
    if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
        break
    print("Could not use:", best.description, "(shift grid not available)")
print("Transformation used:", best.description)
print("Stated accuracy (m):", best.accuracy, "  (-1 means unknown)")
if i > 0:
    print("NOTE: not the most accurate method. Tell Claude before going on.")
df["x"], df["y"] = x, y

# How far did the datum change move the points? Compare with pretending
# the coordinates were already NAD83 (no datum shift at all).
no_shift = pyproj.Transformer.from_crs("EPSG:4269", "EPSG:26910", always_xy=True)
x0, y0 = no_shift.transform(df["lon"].values, df["lat"].values)
shift = np.hypot(df["x"] - x0, df["y"] - y0)
print(f"Datum shift applied: {shift.median():.0f} m (range {shift.min():.0f}-{shift.max():.0f} m)")

to_nad83 = pyproj.Transformer.from_crs("EPSG:4267", "EPSG:4269", always_xy=True)
df["lon83"], df["lat83"] = to_nad83.transform(df["lon"].values, df["lat"].values)
df.to_csv("data/WA_3036_utm.csv", index=False)
print("Saved data/WA_3036_utm.csv")

# ---- 2. Gridding ----------------------------------------------------------
spacing = 400      # meters per cell: about 1/4 of the 1-mile line spacing
max_dist = 1000    # blank any cell farther than this from a real reading
coords = (df["x"].values, df["y"].values)

# Combine readings that fall in the same 400 m block (median), then fit.
reducer = vd.BlockReduce(np.median, spacing=spacing)
bcoords, bres = reducer.filter(coords, df["residual"].values)
print(f"\nPoints after block reduction: {len(bres)} (from {len(df)})")

gridder = vd.Cubic().fit(bcoords, bres)
region = vd.get_region(coords)
gx, gy = vd.grid_coordinates(region, spacing=spacing)
gz = gridder.predict((gx, gy))
keep = vd.distance_mask(coords, maxdist=max_dist, coordinates=(gx, gy))
gz = np.where(keep, gz, np.nan)
print(f"Grid size: {gx.shape[1]} columns x {gx.shape[0]} rows, "
      f"{np.isfinite(gz).sum()} cells with data")

grid = vd.make_xarray_grid((gx, gy), gz, data_names="residual",
                           dims=("northing", "easting"))
grid.attrs["crs"] = "EPSG:26910 (NAD83 / UTM zone 10N)"
grid.attrs["units"] = "nT"
grid.to_netcdf("data/residual_grid.nc")
print("Saved data/residual_grid.nc")

# ---- 3. Check: can the grid predict a line it never saw? ------------------
# Cubic passes exactly through every reading, so comparing it with the data it
# was built from proves nothing. Instead, hide one whole line, grid without it,
# and see how well the grid guesses that line's real values.
print("\nHidden-line test (grid built without the line, then compared to it):")
for test_line in [10, 20, 30, 40, 50]:
    hide = df["line_no"] == test_line
    if hide.sum() == 0:
        continue
    train = (df.loc[~hide, "x"].values, df.loc[~hide, "y"].values)
    g = vd.Cubic().fit(train, df.loc[~hide, "residual"].values)
    guess = g.predict((df.loc[hide, "x"].values, df.loc[hide, "y"].values))
    err = np.abs(df.loc[hide, "residual"].values - guess)
    print(f"  line {test_line}: typical miss {np.nanmedian(err):.0f} nT, "
          f"worst {np.nanmax(err):.0f} nT")

# ---- 4. Map ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 9))
im = ax.pcolormesh(gx / 1000, gy / 1000, gz, cmap="RdBu_r", vmin=-500, vmax=1000,
                   shading="auto")
ax.plot(df["x"] / 1000, df["y"] / 1000, ",", color="k", alpha=0.3)
ax.set_aspect("equal")
ax.set_xlabel("Easting (km, UTM 10N)")
ax.set_ylabel("Northing (km, UTM 10N)")
ax.set_title(f"Residual magnetic field, gridded at {spacing} m")
fig.colorbar(im, ax=ax, label="Residual (nT)", shrink=0.8)
fig.savefig("residual_grid.png", dpi=150, bbox_inches="tight")
print("Saved residual_grid.png")
