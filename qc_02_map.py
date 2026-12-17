import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/WA_3036_clean.csv")
df = df.sort_values(["line_no", "fiducial"])   # put each line's readings in flight order

print("Line numbers in file:", sorted(df["line_no"].unique())[:15], "...")
print("Line 19 rows:", (df["line_no"] == 19).sum())

# QC 5: IGRF smoothness - the step between neighboring readings on the same line
df["igrf_step"] = df.groupby("line_no")["igrf"].diff().abs()
print("\nLargest IGRF step between neighboring readings (nT):", df["igrf_step"].max())
print("Steps over 10 nT:", (df["igrf_step"] > 10).sum())

# QC 6: spikes - very large jumps in the residual between neighboring readings
df["res_step"] = df.groupby("line_no")["residual"].diff().abs()
print("\nLargest residual jump (nT):", df["res_step"].max())
print("Jumps over 300 nT:")
print(df.loc[df["res_step"] > 300, ["line_no", "lon", "lat", "residual", "res_step"]])

# Map: every reading colored by residual, line 19 outlined in black
fig, ax = plt.subplots(figsize=(8, 9))
sc = ax.scatter(df["lon"], df["lat"], c=df["residual"], cmap="RdBu_r",
                vmin=-500, vmax=1000, s=4)
l19 = df[df["line_no"] == 19]
ax.plot(l19["lon"], l19["lat"], color="black", linewidth=1, label="Line 19")
plt.colorbar(sc, label="Residual magnetic field (nT)")
ax.set_title("1973 Puget Sound aeromagnetic survey: residual field by flight line")
ax.set_xlabel("Longitude (NAD27)"); ax.set_ylabel("Latitude (NAD27)")
ax.legend()
plt.savefig("residual_points.png", dpi=150, bbox_inches="tight")
print("\nSaved residual_points.png")