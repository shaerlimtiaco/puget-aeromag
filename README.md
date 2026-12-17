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

## Layout

```
src/aeromag_qc/   reusable, tested functions (the package)
tests/            pytest tests for the package
qc_*.py           quality-control steps, in order
grid_*.py         gridding, reduction to the pole, edge detection
```

## Run it

```
pip install -e ".[dev]"
pytest
```

Tests also run automatically on GitHub for every push (Python 3.11 and 3.12).

## Data

USGS aeromagnetic survey WA_3036 (Puget Sound, 1973). The data files are not stored in this repository; download them from USGS into a `data/` folder.
