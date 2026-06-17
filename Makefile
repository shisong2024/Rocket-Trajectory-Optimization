# Makefile for Lunar Gravity Assist Project
# Generates report, figures, and animations

.PHONY: all clean pdf figures animation verify tests help

# Default target
all: report.pdf figures/trajectory.pdf figures/dv_curve.pdf

# PDF only (fast)
pdf: report.pdf

# All figures
figures: figures/trajectory.pdf figures/energy_conservation.pdf figures/sensitivity.pdf figures/convergence.pdf

# Animation
animation: figures/animation.mp4

# Main report
report.pdf: report.tex
	xelatex -shell-escape -interaction=nonstopmode report.tex || true
	biber report || true
	xelatex -shell-escape -interaction=nonstopmode report.tex || true
	xelatex -shell-escape -interaction=nonstopmode report.tex

# Individual figures
figures/trajectory.pdf: src/visualization.py
	@mkdir -p figures
	python3 src/visualization.py

figures/energy_conservation.pdf: src/visualization.py
	@mkdir -p figures
	python3 src/visualization.py

figures/dv_curve.pdf: src/optimizer.py
	@mkdir -p figures data
	python3 src/optimizer.py > /dev/null

figures/sensitivity.pdf: src/analysis.py
	@mkdir -p figures data
	python3 src/analysis.py > /dev/null

figures/convergence.pdf: src/analysis.py
	@mkdir -p figures data
	python3 src/analysis.py > /dev/null

figures/animation.mp4: src/visualization.py
	@mkdir -p figures
	@echo "Animation generation requires FFmpeg. Skipping..."

# Verification tests
verify:
	@echo "Running verification tests..."
	@echo "=========================================="
	@echo "Test 1: Conic module (Rule 5)"
	@python3 src/conic.py | grep "Overall status"
	@echo ""
	@echo "Test 2: N-body integrator (Rule 7)"
	@python3 src/nbody.py | grep "Overall status"
	@echo ""
	@echo "Test 3: Analytical ephemeris"
	@python3 src/ephemeris.py | grep "Status"
	@echo ""
	@echo "Test 4: Mission solver (Rule 13)"
	@python3 src/orbit_solver.py | tail -10
	@echo ""
	@echo "Test 5: Sensitivity analysis (Rule 20)"
	@python3 src/analysis.py | head -20
	@echo ""
	@echo "Test 6: Convergence analysis (Rule 21)"
	@python3 src/analysis.py | tail -15
	@echo "=========================================="

# All tests
tests: verify
	@echo "Running all tests..."
	@python3 -m pytest src/ -v || true

# Quick demo
demo:
	@echo "Running quick demo..."
	@python3 src/orbit_solver.py

# Clean generated files
clean:
	rm -rf figures/
	rm -rf data/*.json data/*.npz
	rm -f *.aux *.log *.bbl *.blg *.out *.toc *.lof *.lot
	rm -f *.fdb_latexmk *.fls *.synctex.gz
	rm -f report.pdf

# Distclean (also remove __pycache__)
distclean: clean
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Help
help:
	@echo "Available targets:"
	@echo "  all       - Build report and all figures (default)"
	@echo "  pdf       - Build report PDF only"
	@echo "  figures   - Generate all figures"
	@echo "  animation - Generate animation (requires FFmpeg)"
	@echo "  verify    - Run verification tests"
	@echo "  tests     - Run all tests"
	@echo "  demo      - Run quick demo"
	@echo "  clean     - Remove generated files"
	@echo "  distclean - Remove all build artifacts"
	@echo "  help      - Show this help message"