import pandas as pd

cols = ["line_no", "directn", "lon", "lat", "year", "jul_day", "fiducial",
        "radar", "barom", "totmag", "resmag"]

# Fixed-width text with no header: split on any run of spaces
df = pd.read_csv("data/WA_3036.xyz", sep=r"\s+", header=None, names=cols)

print("Rows:", len(df))
print("Flight lines:", df["line_no"].nunique())

# QC 1: missing values (-9999.9) in each column
for c in ["radar", "barom", "totmag", "resmag"]:
    print(f"{c:7} missing: {(df[c] == -9999.9).sum()}")

# Remove the +1000 nT datum to get the true residual
good = df[(df["totmag"] != -9999.9) & (df["resmag"] != -9999.9)].copy()
good["residual"] = good["resmag"] - 1000

# QC 2: rebuild the IGRF the processors removed; it should vary smoothly
good["igrf"] = good["totmag"] - good["residual"]

print("\nTrue residual (nT):")
print(good["residual"].describe().round(1))
print("\nRebuilt IGRF (nT):")
print(good["igrf"].describe().round(1))

# QC 3: flight direction of each line, worked out from start and end latitude
ends = good.groupby("line_no")["lat"].agg(["first", "last"])
ends["direction"] = ends.apply(lambda r: "north" if r["last"] > r["first"] else "south", axis=1)
print("\nLines flown north vs south:")
print(ends["direction"].value_counts())

# QC 4: is line 190 (the one with the noted path deviation) in the file?
print("\nLine 190 rows:", (df["line_no"] == 190).sum())

good.to_csv("data/WA_3036_clean.csv", index=False)
print("\nSaved data/WA_3036_clean.csv")