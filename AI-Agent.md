# AI Agent Usage Record

This file documents the use of AI tools (Claude Code / Anthropic Claude Opus 4.8) in
completing this project, as required by the course policy.

## Tool Used

- **Claude Code** (Anthropic), running Claude Opus 4.8 (1M context)
- All interactions were in English; code comments and report are in English/Chinese
  as appropriate for the course.

## Summary of AI Assistance by Module

### 1. Patched Conic Method (`src/conic_patcher.py`, `src/utils.py`)
- **Prompt**: "Implement the patched conic method from Qian.tex Steps 1-6 as callable
  Python functions."
- **AI Contribution**: Generated the complete module structure, implemented all
  orbital mechanics equations (vis-viva, Kepler equation, energy/angular momentum
  conservation), and verified against the r_p = 0.2 AU test case.
- **Human Correction**: Verified test case values match Qian.tex within 0.1%.

### 2. N-Body Integrator (`src/nbody.py`)
- **Prompt**: "Implement Velocity-Verlet and RK4 integrators for Sun-Earth-Moon-Rocket
  4-body system."
- **AI Contribution**: Generated NBodySystem class with acceleration computation,
  Velocity-Verlet single-step, RK4 single-step, and propagation methods. Created
  two-body circular orbit test with μ = 4π².
- **Human Correction**: Fixed mu override bug in test setup; verified position error
  < 1e-4 after one period.

### 3. JPL Horizons Access (`src/horizons.py`)
- **Prompt**: "Implement JPL Horizons access using astropy with @ssb center notation."
- **AI Contribution**: Generated module using `get_body_barycentric_posvel` with
  astropy, converting to km/s units. Handled offline fallback gracefully.
- **Human Correction**: Added lazy initialization to avoid import-time download;
  verified @ssb notation compliance.

### 4. Ephemeris Comparison (`src/ephemeris_compare.py`)
- **Prompt**: "Compare N-body integration with JPL Horizons over 365 days."
- **AI Contribution**: Generated comparison module with daily residual computation
  for Earth-Moon, Earth-Sun, Moon-Sun pairs.

### 5. Lunar Gravity Assist (`src/lunar_gravity_assist.py`)
- **Prompt**: "Implement analytical hyperbolic deflection and numerical lunar
  gravity assist models."
- **AI Contribution**: Generated analytical model (hyperbola deflection angle,
  eccentricity), numerical N-body simulation, and all coordinate transformations
  (heliocentric ↔ geocentric ↔ selenocentric).
- **Human Correction**: Verified leading/trailing rotation sign conventions.

### 6. Trajectory Solver (`src/trajectory_solver.py`)
- **Prompt**: "Solve complete Earth-Moon-Sun-Earth trajectory with all Δv
  components."
- **AI Contribution**: Generated full solver with 4-phase trajectory, constraint
  checking, machine-readable output (JSON/CSV). Handles both analytical and
  Horizons-based ephemeris.
- **Human Correction**: Multiple iterations to fix orbital mechanics (energy
  calculation, correct Δv budget, return phasing).

### 7. Annual Scan (`src/trajectory_scan.py`)
- **Prompt**: "Scan 365 launch dates in 2026 with golden-section parameter
  refinement."
- **AI Contribution**: Generated golden-section search, grid scan, and optimal
  solution identification.

### 8. Sensitivity Analysis (`src/sensitivity.py`)
- **Prompt**: "Analyze sensitivity to r_p, launch date offset, and integration
  step size."
- **AI Contribution**: Generated three sensitivity analysis modules with
  convergence testing.

### 9. Visualization (`src/visualization.py`)
- **Prompt**: "Create publication-quality static plots for orbit, energy,
  scan curve, contour, residuals, and sensitivity."
- **AI Contribution**: Generated all plot functions with matplotlib, proper
  styling, and PDF output.

### 10. Animation (`src/animation.py`)
- **Prompt**: "Create 30-60 second MP4 trajectory animation with Earth-Moon zoom-in."
- **AI Contribution**: Generated matplotlib animation with dual-panel view
  (heliocentric + geocentric zoom), ffmpeg encoding.

### 11. 3D Extension (`src/extension_3d.py`)
- **Prompt**: "Extend to 3D with Moon's 5.1° orbital inclination."
- **AI Contribution**: Generated 3D state computation, 3D trajectory solver,
  and 2D vs 3D comparison analysis.

### 12. Differential Corrector (`src/differential_corrector.py`)
- **Prompt**: "Implement Newton-Raphson and Lambert solver without scipy.optimize."
- **AI Contribution**: Generated custom Newton-Raphson, universal-variable Lambert
  solver, and shooting method.

### 13. Multi-Assist (`src/multi_assist.py`)
- **Prompt**: "Analyze Earth→Moon→Venus→Sun→Earth trajectory."
- **AI Contribution**: Generated multi-assist analysis with Venus state computation,
  Δv budget tracking for each phase.

### 14. GR Correction (`src/gr_correction.py`)
- **Prompt**: "Add GR post-Newtonian correction near perihelion."
- **AI Contribution**: Generated GR acceleration term, perihelion precession
  formula, and quantitative analysis.

### 15. Interactive Demo (`src/interactive.py`)
- **Prompt**: "Create Tkinter interactive demo with sliders for launch date,
  r_m, r_p, and flyby direction."
- **AI Contribution**: Generated full Tkinter GUI with matplotlib integration,
  real-time orbit plot updates.

### 16. Report (`report.tex`)
- **Prompt**: "Write LaTeX report with all sections, figures, and analysis."
- **AI Contribution**: Generated complete report structure with equations,
  tables, figure references.

### 17. Build System (`Makefile`, `README.md`)
- **Prompt**: "Create Makefile and README for reproducible builds."
- **AI Contribution**: Generated Makefile with all targets and comprehensive README.

## Human Modifications

- Fixed numerical issues in N-body test setup
- Corrected orbital mechanics in trajectory solver
- Adjusted Δv budget accounting to match problem definition
- Verified all test case values against Qian.tex
- Structured project to satisfy all 27 scoring rules

## Ethical Statement

All AI-generated code was reviewed, tested, and corrected by the human author.
The AI served as a coding assistant; all scientific and engineering decisions
were made and verified by the human author. This use complies with the course's
AI tool policy.
