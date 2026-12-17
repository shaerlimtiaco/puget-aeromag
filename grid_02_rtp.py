# Grid 2: reduction to the pole (RTP) on the eastern block.
import numpy as np
import xarray as xr
import harmonica as hm
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Earth's field direction during the survey (IGRF, mid-1973, 47.6 N 122.7 W,
# 3000 ft). Inclination = how steeply it dips into the ground.
# Declination = how far magnetic north was from true north.
INC, DEC = 69.9, 21.6

grid = xr.open_dataset("data/residual_grid.nc")["residual"]

# 1. Crop to the eastern block, the part with nearly no holes.
east = grid.sel(easting=slice(508_000, 547_000))
holes = east.isnull()
print(f"Eastern block: {east.sizes['easting']} x {east.sizes['northing']} cells, "
      f"{holes.mean().item():.1%} empty")

# 2. Fill the few holes temporarily (the math can't handle gaps).
#    Each empty cell borrows the value of the nearest real cell.
E, N = np.meshgrid(east.easting.values, east.northing.values)
ok = ~holes.values
filled = east.copy()
filled.values = griddata((E[ok], N[ok]), east.values[ok], (E, N), method="nearest")

# 3. Pad the edges so the math doesn't wrap one edge around onto the other.
#    Padding repeats the edge values outward, then we cut it off afterward.
mean = float(filled.mean())
pad = 25  # cells, about 10 km on each side
step = float(east.easting[1] - east.easting[0])
padded = xr.DataArray(
    np.pad(filled.values - mean, pad, mode="edge"),
    dims=("northing", "easting"),
    coords={"northing": east.northing.values[0] + step * np.arange(-pad, east.sizes["northing"] + pad),
            "easting": east.easting.values[0] + step * np.arange(-pad, east.sizes["easting"] + pad)})

# 4. Reduction to the pole.
rtp = hm.reduction_to_pole(padded, inclination=INC, declination=DEC)
rtp = rtp.isel(northing=slice(pad, -pad), easting=slice(pad, -pad)) + mean
rtp = rtp.assign_coords(easting=east.easting, northing=east.northing)
rtp = rtp.where(~holes)  # put the holes back: never show data we don't have
rtp.name = "rtp"
rtp.attrs.update(units="nT", inclination=INC, declination=DEC,
                 crs="EPSG:26910 (NAD83 / UTM zone 10N)")
rtp.to_netcdf("data/rtp_east.nc")
print("Saved data/rtp_east.nc")

# 5. How much did things move? Compare where the strongest high sits.
def peak(g):
    i = np.unravel_index(np.nanargmax(g.values), g.shape)
    return g.easting.values[i[1]] / 1000, g.northing.values[i[0]] / 1000

print(f"Strongest high before RTP: east {peak(east)[0]:.1f} km, north {peak(east)[1]:.1f} km")
print(f"Strongest high after RTP:  east {peak(rtp)[0]:.1f} km, north {peak(rtp)[1]:.1f} km")
print(f"Value range before: {np.nanmin(east):.0f} to {np.nanmax(east):.0f} nT")
print(f"Value range after:  {np.nanmin(rtp):.0f} to {np.nanmax(rtp):.0f} nT")

# 6. Side-by-side maps.
fig, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
for ax, g, title in [(axes[0], east, "Residual (as flown)"),
                     (axes[1], rtp, "Reduced to the pole")]:
    im = ax.pcolormesh(g.easting / 1000, g.northing / 1000, g, cmap="RdBu_r",
                       vmin=-500, vmax=1000, shading="auto")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Easting (km, UTM 10N)")
    ax.axhline(5268, color="k", lw=0.6, ls="--")  # the edge we're watching
axes[0].set_ylabel("Northing (km, UTM 10N)")
fig.colorbar(im, ax=axes, label="nT", shrink=0.7)
fig.suptitle("Eastern block: before and after reduction to the pole")
fig.savefig("rtp_compare.png", dpi=150, bbox_inches="tight")
print("Saved rtp_compare.png")
