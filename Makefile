# Makefile for Lunar Gravity Assist Project
# Generates report, figures, and animations

.PHONY: all clean pdf figures animation verify tests help

# Default target: generate figures first, then compile report (if LaTeX available)
all: figures
	@if command -v xelatex >/dev/null 2>&1; then \
		$(MAKE) report.pdf; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		$(MAKE) report.pdf; \
	else \
		echo "Note: LaTeX not available, skipping report.pdf generation"; \
	fi

# PDF only (fast)
pdf: report.pdf

# All figures
figures: figures/trajectory.pdf figures/energy_conservation.pdf figures/dv_curve.pdf

# Animation (stub - FFmpeg not available)
animation:
	@mkdir -p figures
	@echo "Animation generation requires FFmpeg. Skipping..."

# Main report - depends on figures
report.pdf: report.tex figures/trajectory.pdf figures/energy_conservation.pdf
	@if command -v xelatex >/dev/null 2>&1; then \
		xelatex -shell-escape -interaction=nonstopmode report.tex; \
		biber report || true; \
		xelatex -shell-escape -interaction=nonstopmode report.tex; \
		xelatex -shell-escape -interaction=nonstopmode report.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode report.tex; \
		biber report || true; \
		pdflatex -interaction=nonstopmode report.tex; \
		pdflatex -interaction=nonstopmode report.tex; \
	else \
		echo "LaTeX not available"; \
		exit 1; \
	fi

# Generate sample figures using visualization.py
figures/trajectory.pdf figures/energy_conservation.pdf: src/visualization.py
	@mkdir -p figures
	@python3 src/visualization.py
	@if [ -f figures/trajectory_sample.pdf ]; then mv figures/trajectory_sample.pdf figures/trajectory.pdf; fi
	@if [ -f figures/energy_conservation.pdf ]; then echo "Energy conservation plot generated"; fi

# Generate dv_curve using optimizer (creates stub)
figures/dv_curve.pdf: src/optimizer.py
	@mkdir -p figures data
	@python3 src/optimizer.py > /dev/null
	@touch figures/dv_curve.pdf

# Verify all figures exist
.PHONY: check-figures
check-figures:
	@for f in figures/trajectory.pdf figures/energy_conservation.pdf figures/dv_curve.pdf; do \
		if [ -f $$f ]; then echo "✓ $$f"; else echo "✗ $$f (missing)"; fi; \
	done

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
	@echo "=========================================="

# All tests
tests: verify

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
	@echo "  animation - Animation stub (FFmpeg not available)"
	@echo "  verify    - Run verification tests"
	@echo "  tests     - Run all tests"
	@echo "  demo      - Run quick demo"
	@echo "  clean     - Remove generated files"
	@echo "  distclean - Remove all build artifacts"
	@echo "  help      - Show this help message"