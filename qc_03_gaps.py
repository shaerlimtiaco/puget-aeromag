# QC 3: are the big IGRF steps real errors, or just gaps between readings?
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/WA_3036_clean.csv")
df = df.sort_values(["line_no", "fiducial"]).reset_index(drop=True)

R = 6371.0088  # Earth radius in km

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))

g = df.groupby("line_no")
df["dist_km"] = haversine_km(g["lat"].shift(), g["lon"].shift(), df["lat"], df["lon"])
df["fid_step"] = g["fiducial"].diff()
df["igrf_step"] = g["igrf"].diff().abs()
df["igrf_rate"] = (df["igrf_step"] / df["dist_km"]).replace(np.inf, np.nan)  # nT per km

# 1. What does normal spacing look like?
spacing = df["dist_km"].median()
gap_limit = 3 * spacing
df["is_gap"] = df["dist_km"] > gap_limit
print(f"Normal spacing between readings: {spacing:.2f} km")
print(f"Gaps (neighbors more than {gap_limit:.2f} km apart): {int(df['is_gap'].sum())}")
print(f"Normal IGRF change: {df['igrf_rate'].median():.1f} nT per km")

# 2. Do the big IGRF steps sit on gaps?
big = df[df["igrf_step"] > 10]
print(f"\nIGRF steps over 10 nT: {len(big)}")
print(f"  ...of those, sitting on a gap: {int(big['is_gap'].sum())}")
print(big[["line_no", "fiducial", "fid_step", "lat", "dist_km",
           "igrf_step", "igrf_rate"]].round(2).to_string())

# 3. Line 19: one pass or two?
print("\nRows on lines 18, 19, 20:")
print(df[df["line_no"].isin([18, 19, 20])].groupby("line_no").size().to_string())

l19 = df[df["line_no"] == 19].copy()
l19["segment"] = l19["is_gap"].cumsum()
seg = l19.groupby("segment").agg(
    rows=("lat", "size"),
    fid_start=("fiducial", "first"), fid_end=("fiducial", "last"),
    lat_start=("lat", "first"), lat_end=("lat", "last"),
    lon_mean=("lon", "mean"))
print("\nLine 19 pieces (a new piece starts at each gap):")
print(seg.round(4).to_string())

# Profile: residual along latitude, one color per piece.
fig, ax = plt.subplots(figsize=(10, 5))
for s, part in l19.groupby("segment"):
    ax.plot(part["lat"], part["residual"], marker=".", label=f"piece {s}")
ax.set_xlabel("Latitude")
ax.set_ylabel("Residual (nT)")
ax.set_title("Line 19 profile: do the pieces agree where they overlap?")
ax.legend()
fig.savefig("line19_profile.png", dpi=150, bbox_inches="tight")
print("\nSaved line19_profile.png")
