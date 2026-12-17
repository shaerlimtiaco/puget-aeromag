# QC 5: crossover check - compare values wherever a tie line crosses a regular line.
# The crossover math lives in the tested package (aeromag_qc.qc.crossovers).
import pandas as pd

from aeromag_qc.qc import crossovers

df = pd.read_csv("data/WA_3036_qc.csv")
x = crossovers(df)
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
