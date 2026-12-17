# QC 4: remove the bad line 19 points, find the tie lines, and compare values
# wherever a tie line crosses a regular line (a "crossover" check).
import numpy as np
import pandas as pd

df = pd.read_csv("data/WA_3036_clean.csv")

# 1. Drop the 10 out-of-order line 19 points (failed the profile test in QC 3).
bad = (df["line_no"] == 19) & df["fiducial"].between(58495, 58624)
print(f"Dropping {int(bad.sum())} line 19 points (fiducials 58495-58624)")
with open("qc_log.txt", "a") as log:
    log.write("QC4: dropped line 19 fiducials 58495-58624 (10 points). "
              "Out of fiducial order, and residuals disagreed with the rest of "
              "line 19 at the same latitude by up to ~450 nT (line19_profile.png).\n")
df = df[~bad].copy()
df.to_csv("data/WA_3036_qc.csv", index=False)
print(f"Saved data/WA_3036_qc.csv with {len(df)} rows")

# 2. Which way does each line run? Compare its east-west and north-south extent.
lat0 = np.radians(df["lat"].mean())
df["x_km"] = df["lon"] * 111.32 * np.cos(lat0)
df["y_km"] = df["lat"] * 110.57
ext = df.groupby("line_no").agg(rows=("lat", "size"),
                                 ew_km=("x_km", lambda s: s.max() - s.min()),
                                 ns_km=("y_km", lambda s: s.max() - s.min()),
                                 lat_mean=("lat", "mean"), lon_mean=("lon", "mean"))
ext["runs"] = np.where(ext["ew_km"] > ext["ns_km"], "east-west", "north-south")
ties = ext[ext["runs"] == "east-west"]
print(f"\nNorth-south lines: {int((ext['runs'] == 'north-south').sum())}")
print(f"East-west (tie) lines: {len(ties)}")
print(ties.round(3).to_string())

# 3. Crossovers: at each place a tie line crosses a regular line, read the
#    residual on both lines at that spot and take the difference.
rows = []
for t, tie in df[df["line_no"].isin(ties.index)].groupby("line_no"):
    tie = tie.sort_values("lon")
    cross_lat = tie["lat"].mean()
    for n, ns in df[~df["line_no"].isin(ties.index)].groupby("line_no"):
        ns = ns.sort_values("lat")
        cross_lon = ns["lon"].mean()
        # Only count it if both lines actually reach the crossing point.
        if not (tie["lon"].min() <= cross_lon <= tie["lon"].max()):
            continue
        if not (ns["lat"].min() <= cross_lat <= ns["lat"].max()):
            continue
        # Skip crossings that land inside a gap on either line.
        near_ns = (ns["lat"] - cross_lat).abs().min() * 110.57
        near_tie = (tie["lon"] - cross_lon).abs().min() * 111.32 * np.cos(lat0)
        if near_ns > 1.0 or near_tie > 1.0:
            continue
        ns_val = np.interp(cross_lat, ns["lat"], ns["residual"])
        tie_val = np.interp(cross_lon, tie["lon"], tie["residual"])
        rows.append({"tie_line": t, "line_no": n, "lat": cross_lat,
                     "lon": cross_lon, "line_value": ns_val, "tie_value": tie_val,
                     "difference": ns_val - tie_val})

x = pd.DataFrame(rows)
x.to_csv("crossovers.csv", index=False)
print(f"\nCrossovers found: {len(x)}")
print(f"Median difference: {x['difference'].median():.1f} nT")
print(f"Median size of difference (ignoring sign): {x['difference'].abs().median():.1f} nT")

print("\nPer tie line (a consistent offset means that tie line is shifted):")
print(x.groupby("tie_line")["difference"].agg(["count", "median"]).round(1).to_string())

per_line = x.groupby("line_no")["difference"].agg(["count", "median"])
print("\nRegular lines whose crossovers are all shifted the same way by over 30 nT:")
shifted = per_line[(per_line["count"] >= 2) & (per_line["median"].abs() > 30)]
print(shifted.round(1).to_string() if len(shifted) else "  none")

print("\nTen biggest disagreements:")
big = x.reindex(x["difference"].abs().sort_values(ascending=False).index).head(10)
print(big.round(2).to_string(index=False))
print("\nSaved crossovers.csv")
