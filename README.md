# Rocket Trajectory Optimization Project

## Overview

This project solves the problem: **launch a rocket from Earth, use the Moon's gravity for a velocity assist, fly around the Sun, and return to Earth** — finding the optimal launch date in 2026 that minimizes total Δv.

Based on Qian Xuesen's "Introduction to Interplanetary Navigation" (2008), Chapters 5-6: Patched Conic Method.

## Quick Start

### Prerequisites

- Python 3.10+
- Required packages: `numpy`, `scipy`, `matplotlib`, `astropy`, `jplephem`
- XeLaTeX (for PDF report)
- ffmpeg (for MP4 animation)

### Install dependencies

```bash
pip install numpy scipy matplotlib astropy jplephem
```

### Run the project

```bash
# Quick test (5 dates, no Horizons, ~2 minutes)
make run-quick

# Generate all outputs (plots + animation + PDF)
make all

# Generate only static plots
make plots

# Generate only PDF report
make pdf

# Run interactive GUI
make interactive

# Clean generated files
make clean
```

## Output Files

After running `make all`, the following are generated:

- `data/orbit_diagram.pdf` — Heliocentric transfer orbit diagram
- `data/energy_conservation.pdf` — Energy conservation monitoring
- `data/scan_curve.pdf` — Δv_total vs launch date (annual scan)
- `data/contour.pdf` — (t₀, r_p) contour plot
- `data/sensitivity_analysis.pdf` — Sensitivity analysis plots
- `data/trajectory_animation.mp4` — 30-60s orbit animation
- `data/trajectory_result.json` — Machine-readable result summary
- `data/trajectory_result.csv` — CSV result summary
- `data/best_trajectory.json` — Optimal trajectory details
- `data/scan_results.json` — Full scan results
- `report.pdf` — Complete LaTeX report

## Full Pipeline

For the complete pipeline (runs in ~10-20 minutes):

```bash
make run-all
```

This executes:
1. Patched conic method verification
2. N-body integrator test
3. Ephemeris comparison (requires internet for JPL Horizons)
4. Lunar gravity assist (analytical + numerical)
5. Single-point trajectory solution
6. Annual scan (365 dates with parameter refinement)
7. Sensitivity analysis
8. All extension modules (3D, GR, differential corrector, multi-assist)
9. Visualization and animation generation

## Reproducibility

All key results are cached in the `data/` directory. The analytical ephemeris model
is used when JPL Horizons is unavailable. For the full Horizons comparison, internet
access is required on first run for ephemeris file download.

The full 365-date scan takes approximately 2-4 hours on a standard laptop.
Use `make run-quick` for a 5-date preview that runs in ~2 minutes.

## Project Structure

```
├── report.tex          # LaTeX report
├── Makefile            # Build system
├── README.md           # This file
├── AI-Agent.md         # AI tool usage record
├── src/
│   ├── utils.py                # Constants and utilities
│   ├── conic_patcher.py        # Patched conic method (Rules 4, 5)
│   ├── nbody.py                # N-body integrator (Rules 6, 7)
│   ├── horizons.py             # JPL Horizons access (Rule 8)
│   ├── ephemeris_compare.py    # Ephemeris comparison (Rule 9)
│   ├── lunar_gravity_assist.py # Lunar assist (Rules 10, 11, 12)
│   ├── trajectory_solver.py    # Trajectory solver (Rules 13-18)
│   ├── trajectory_scan.py      # Annual scan (Rule 19)
│   ├── sensitivity.py          # Sensitivity analysis (Rules 20, 21)
│   ├── visualization.py        # Static plots
│   ├── animation.py            # MP4 animation
│   ├── extension_3d.py         # 3D extension (Rule 22)
│   ├── differential_corrector.py # Custom corrector (Rule 23)
│   ├── multi_assist.py         # Multi-assist (Rule 24)
│   ├── interactive.py          # Interactive demo (Rule 25)
│   ├── gr_correction.py        # GR correction (Rule 26)
│   └── main.py                 # Main pipeline runner
└── data/               # Output directory
```

## Author

This project was completed as part of the AI4-Math Final Project.
