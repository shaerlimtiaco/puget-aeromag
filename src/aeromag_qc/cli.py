"""The aeromag-qc command.

Examples:
    aeromag-qc gaps data/WA_3036_clean.csv
    aeromag-qc crossovers data/WA_3036_qc.csv --out crossovers.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from aeromag_qc import __version__
from aeromag_qc.qc import crossovers, flag_gaps, neighbor_distances


def load(path, needed):
    """Read a CSV and make sure it has the columns this command needs."""
    p = Path(path)
    if not p.exists():
        sys.exit(f"Error: file not found: {p}")
    df = pd.read_csv(p)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"Error: {p.name} is missing column(s): {', '.join(missing)}")
    return df


def run_gaps(args):
    df = neighbor_distances(load(args.csv, ["line_no", "fiducial", "lat", "lon"]))
    is_gap, spacing = flag_gaps(df["dist_km"], factor=args.factor)
    print(f"Normal spacing: {spacing:.2f} km")
    print(f"Gaps (more than {args.factor:g}x normal spacing): {int(is_gap.sum())}")
    if args.out:
        df[is_gap].to_csv(args.out, index=False)
        print(f"Saved gap rows to {args.out}")


def run_crossovers(args):
    x = crossovers(load(args.csv, ["line_no", "lat", "lon", args.value]), value_col=args.value)
    if x.empty:
        print("No crossovers found (no east-west tie lines cross the other lines).")
        return
    print(f"Crossovers: {len(x)}")
    print(f"Median difference: {x['difference'].median():.1f}")
    print(f"Median size of difference: {x['difference'].abs().median():.1f}")
    print(f"Within {args.tolerance:g}: {(x['difference'].abs() <= args.tolerance).mean():.0%}")
    if args.out:
        x.to_csv(args.out, index=False)
        print(f"Saved crossovers to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="aeromag-qc", description="Quality-control checks for airborne magnetic survey data."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("gaps", help="find gaps between readings along each line")
    g.add_argument("csv", help="CSV with line_no, fiducial, lat, lon")
    g.add_argument(
        "--factor",
        type=float,
        default=3.0,
        help="a gap is this many times the normal spacing (default 3)",
    )
    g.add_argument("--out", help="save the gap rows to this CSV")
    g.set_defaults(func=run_gaps)

    c = sub.add_parser("crossovers", help="compare values where tie lines cross regular lines")
    c.add_argument("csv", help="CSV with line_no, lat, lon and a value column")
    c.add_argument("--value", default="residual", help="column to compare (default residual)")
    c.add_argument(
        "--tolerance",
        type=float,
        default=20.0,
        help="report the share of crossings within this difference (default 20)",
    )
    c.add_argument("--out", help="save every crossover to this CSV")
    c.set_defaults(func=run_crossovers)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
