# QC 5: a sharper crossover check.
# Fix from QC 4: tie lines aren't perfectly straight (line 1005 drifts 2.3 km
# north-south), so read the tie line's ACTUAL latitude at each crossing instead
# of its average latitude. Also measure how steep the field is at each crossing.
import numpy as np
import pandas as pd

df = pd.read_csv("data/WA_3036_qc.csv")
lat0 = np.radians(df["lat"].mean())
KM_LAT = 110.57
KM_LON = 111.32 * np.cos(lat0)

is_tie = df["line_no"] >= 1000
rows = []
for t, tie in df[is_tie].groupby("line_no"):
    tie = tie.sort_values("lon")
    for n, ns in df[~is_tie].groupby("line_no"):
        ns = ns.sort_values("lat")
        # First guess at where they cross, then refine using each line's real path.
        cross_lon = ns["lon"].mean()
        if not (tie["lon"].min() <= cross_lon <= tie["lon"].max()):
            continue
        cross_lat = np.interp(cross_lon, tie["lon"], tie["lat"])
        if not (ns["lat"].min() <= cross_lat <= ns["lat"].max()):
            continue
        cross_lon = np.interp(cross_lat, ns["lat"], ns["lon"])
        cross_lat = np.interp(cross_lon, tie["lon"], tie["lat"])
        # Skip crossings that land in a gap on either line.
        if (ns["lat"] - cross_lat).abs().min() * KM_LAT > 1.0:
            continue
        if (tie["lon"] - cross_lon).abs().min() * KM_LON > 1.0:
            continue
        ns_val = np.interp(cross_lat, ns["lat"], ns["residual"])
        tie_val = np.interp(cross_lon, tie["lon"], tie["residual"])
        # Steepness of the field along the regular line, about 1 km either side.
        d = 1.0 / KM_LAT
        grad = abs(np.interp(cross_lat + d, ns["lat"], ns["residual"])
                   - np.interp(cross_lat - d, ns["lat"], ns["residual"])) / 2.0
        rows.append({"tie_line": t, "line_no": n, "lat": round(cross_lat, 4),
                     "lon": round(cross_lon, 4), "line_value": ns_val,
                     "tie_value": tie_val, "difference": ns_val - tie_val,
                     "steepness_nT_per_km": grad})

x = pd.DataFrame(rows)
x["steep"] = x["steepness_nT_per_km"] > 50
x.to_csv("crossovers_v2.csv", index=False)

print(f"Crossovers found: {len(x)}")
print(f"Median difference: {x['difference'].median():.1f} nT")
print(f"Median size of difference: {x['difference'].abs().median():.1f} nT")
print(f"Within 20 nT: {(x['difference'].abs() <= 20).mean():.0%}")

print("\nFlat areas vs steep areas (steep = field changes over 50 nT per km):")
print(x.groupby("steep")["difference"]
       .agg(count="count", median="median",
            typical_size=lambda s: s.abs().median()).round(1).to_string())

flat = x[~x["steep"]]
print("\nPer tie line, flat crossings only (a steady offset = that tie line is shifted):")
print(flat.groupby("tie_line")["difference"].agg(["count", "median"]).round(1).to_string())

print("\nLine 35 and line 1, every crossing:")
print(x[x["line_no"].isin([1, 35])].round(1).to_string(index=False))

print("\nTen biggest disagreements, with steepness:")
big = x.reindex(x["difference"].abs().sort_values(ascending=False).index).head(10)
print(big.drop(columns="steep").round(1).to_string(index=False))
print("\nSaved crossovers_v2.csv")
