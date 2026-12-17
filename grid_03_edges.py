# Grid 3: derivatives that sharpen edges, run on the RTP grid.
import numpy as np
import xarray as xr
import harmonica as hm
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rtp = xr.open_dataset("data/rtp_east.nc")["rtp"]
holes = rtp.isnull()
step = float(rtp.easting[1] - rtp.easting[0])   # 400 m

# Fill holes temporarily and pad edges (same reasons as in grid_02).
E, N = np.meshgrid(rtp.easting.values, rtp.northing.values)
ok = ~holes.values
filled = griddata((E[ok], N[ok]), rtp.values[ok], (E, N), method="nearest")
pad = 25
mean = filled.mean()
padded = xr.DataArray(
    np.pad(filled - mean, pad, mode="edge"), dims=("northing", "easting"),
    coords={"northing": rtp.northing.values[0] + step * np.arange(-pad, rtp.sizes["northing"] + pad),
            "easting": rtp.easting.values[0] + step * np.arange(-pad, rtp.sizes["easting"] + pad)})

# 1. Vertical derivative: how fast the field changes going UP (nT per m).
#    It boosts small, shallow features and sharpens edges.
vdr = hm.derivative_upward(padded).values[pad:-pad, pad:-pad]

# 2. Horizontal gradient: how fast the field changes side to side (nT per km).
#    It peaks right over the edge of a magnetic body.
d_north, d_east = np.gradient(filled, step, step)
hgrad = np.hypot(d_east, d_north) * 1000

# 3. Tilt angle: combines both. Ranges -90 to +90 degrees.
#    Positive over magnetic bodies, negative outside, ZERO right at the edge.
#    It treats weak and strong bodies equally, so faint edges show up too.
tilt = np.degrees(np.arctan2(-vdr, np.hypot(d_east, d_north)))
# The field weakens going up over a magnetic body, so the upward derivative is
# negative there; the minus sign makes tilt positive over highs.

for arr in (vdr, hgrad, tilt):
    arr[holes.values] = np.nan

print(f"Tilt range: {np.nanmin(tilt):.0f} to {np.nanmax(tilt):.0f} degrees")
# Sign check: tilt should be near +90 at the strongest high, -90 at the lowest low.
r = rtp.values
hi = np.unravel_index(np.nanargmax(r), r.shape)
lo = np.unravel_index(np.nanargmin(r), r.shape)
print(f"Tilt at the strongest RTP high: {tilt[hi]:.0f} degrees (should be near +90)")
print(f"Tilt at the deepest RTP low:    {tilt[lo]:.0f} degrees (should be near -90)")

# 4. Trace the edge near north 5268 km: in each column, where is the
#    horizontal gradient strongest between north 5255 and 5285 km?
print("\nEdge trace (strongest side-to-side change, north 5255-5285 km):")
win = (rtp.northing.values >= 5_255_000) & (rtp.northing.values <= 5_285_000)
for col in range(0, rtp.sizes["easting"], 10):
    g = hgrad[win, col]
    if np.all(np.isnan(g)):
        continue
    i = np.nanargmax(g)
    print(f"  east {rtp.easting.values[col] / 1000:6.1f} km -> edge at north "
          f"{rtp.northing.values[win][i] / 1000:6.1f} km  ({np.nanmax(g):.0f} nT/km)")

xr.Dataset({"vdr": (("northing", "easting"), vdr),
            "hgrad": (("northing", "easting"), hgrad),
            "tilt": (("northing", "easting"), tilt)},
           coords={"northing": rtp.northing, "easting": rtp.easting}
           ).to_netcdf("data/edges_east.nc")
print("\nSaved data/edges_east.nc")

# 5. Maps: RTP, horizontal gradient, tilt with its zero line.
ek, nk = rtp.easting / 1000, rtp.northing / 1000
fig, axes = plt.subplots(1, 3, figsize=(15, 9), sharey=True)
panels = [(rtp.values, "Reduced to the pole (nT)", "RdBu_r", -500, 1000),
          (hgrad, "Horizontal gradient (nT/km)", "magma", 0, np.nanpercentile(hgrad, 99)),
          (tilt, "Tilt angle (degrees)", "RdBu_r", -90, 90)]
for ax, (z, title, cmap, lo, hi) in zip(axes, panels):
    im = ax.pcolormesh(ek, nk, z, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Easting (km)")
    fig.colorbar(im, ax=ax, shrink=0.5)
axes[2].contour(ek, nk, tilt, levels=[0], colors="k", linewidths=0.7)
axes[0].set_ylabel("Northing (km, UTM 10N)")
fig.suptitle("Eastern block: edge detection (black line on right = tilt zero = edges)")
fig.savefig("edges_east.png", dpi=150, bbox_inches="tight")
print("Saved edges_east.png")
