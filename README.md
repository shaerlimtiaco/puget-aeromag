# Puget Sound Aeromagnetic Survey: QC, Gridding and Edge Detection

[![tests](https://github.com/shaerlimtiaco/puget-aeromag/actions/workflows/tests.yml/badge.svg)](https://github.com/shaerlimtiaco/puget-aeromag/actions/workflows/tests.yml)

Reprocessing the USGS 1973 Puget Sound aeromagnetic survey (6,723 readings on 74 flight lines) in Python, and turning the work into a tested package, `aeromag_qc`.

## What the analysis found

- **IGRF steps:** all 30 jumps over 10 nT sat on gaps between readings and changed at the normal rate (about 3.7 nT per km), so none were errors.
- **Bad readings:** 10 out-of-order points on line 19 failed a profile test (up to about 450 nT off the rest of the line) and were removed and logged.
- **Leveling:** 184 tie-line crossovers agreed within 9 nT typically (78% within 20 nT), so no leveling correction was applied.
- **Coordinates:** NAD27 converted to NAD83 / UTM zone 10N with NOAA's shift grid (about 103 m shift).
- **Grid:** 400 m cells, blanked beyond 1 km from data; a hidden-line test missed by 8 to 11 nT typically.
- **Reduction to the pole and edges:** after RTP (inclination 69.9°, declination 21.6°), horizontal gradient and tilt angle trace an east-west edge near Bremerton, a candidate for the Seattle Fault zone, still to be checked against USGS fault data.

## The `aeromag_qc` package

The analysis started as one-off scripts. The reusable checks now live in a tested Python package with a command-line tool:

```
pip install -e ".[dev]"
aeromag-qc --help
aeromag-qc gaps data/WA_3036_clean.csv
aeromag-qc crossovers data/WA_3036_qc.csv --out crossovers.csv
```

| Module | What it does |
|---|---|
| `geo.py` | Great-circle distance (`haversine_km`) |
| `qc.py` | Distances along each line, gap detection, line direction, tie-line crossovers |
| `cli.py` | The `aeromag-qc` command (`gaps`, `crossovers`) with clear error messages |

**Testing.** 19 pytest tests. The crossover tests build a small synthetic survey from a known field, plant a 20 nT offset on the tie lines, and check that the code measures exactly -20 nT. Refactors were verified by rerunning the original scripts and confirming identical results (184 crossovers, 46 gaps).

**CI.** GitHub Actions runs Ruff (lint and format) and the full test suite on Python 3.11 and 3.12 for every push.

## Layout

```
src/aeromag_qc/        the package: geo.py, qc.py, cli.py
tests/                 pytest tests (unit, synthetic-survey and command-line)
qc_*.py                quality-control steps, in order (QC 3 and QC 5 now call the package)
grid_*.py              gridding, reduction to the pole, edge detection
.github/workflows/     CI: Ruff + pytest
```

## Develop

```
pip install -e ".[dev]"
ruff check src tests
ruff format src tests
pytest
```

## Data

USGS aeromagnetic survey WA_3036 (Puget Sound, 1973). The data files are not stored in this repository; download them from USGS into a `data/` folder.
