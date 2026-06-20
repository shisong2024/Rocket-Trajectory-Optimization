PYTHON = python3
PROJ_DIR = .

.PHONY: all pdf clean plots animation data test run-all run-quick interactive

all: plots animation pdf
	@echo "=== All outputs generated: plots + animation + report.pdf ==="

plots:
	@echo "=== Generating static plots ==="
	cd $(PROJ_DIR) && $(PYTHON) -c "import sys; sys.path.insert(0,'.'); from src.visualization import generate_all_plots; from src.utils import AU; generate_all_plots(r_p=0.3*AU, output_dir='data')"
	@echo "=== Plots generated in data/ ==="

animation:
	@echo "=== Generating trajectory animation ==="
	cd $(PROJ_DIR) && $(PYTHON) -c "import sys; sys.path.insert(0,'.'); from src.animation import run_animation; run_animation(output_dir='data')" || echo "Animation skipped (ffmpeg may not be available)"
	@echo "=== Animation generated in data/ ==="

pdf: plots
	@echo "=== Compiling LaTeX report ==="
	@if command -v xelatex >/dev/null 2>&1; then \
		cd $(PROJ_DIR) && xelatex -interaction=nonstopmode report.tex && \
		xelatex -interaction=nonstopmode report.tex && \
		echo "=== report.pdf generated (xelatex) ==="; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		cd $(PROJ_DIR) && pdflatex -interaction=nonstopmode report.tex && \
		pdflatex -interaction=nonstopmode report.tex && \
		echo "=== report.pdf generated (pdflatex) ==="; \
	else \
		echo "ERROR: Neither xelatex nor pdflatex found. Install texlive."; \
		exit 1; \
	fi

run-all:
	cd $(PROJ_DIR) && $(PYTHON) -m src.main --no-horizons

run-quick:
	cd $(PROJ_DIR) && $(PYTHON) -m src.main --quick --no-horizons --skip-animation

test:
	cd $(PROJ_DIR) && $(PYTHON) -m src.conic_patcher
	cd $(PROJ_DIR) && $(PYTHON) -m src.nbody
	cd $(PROJ_DIR) && $(PYTHON) -m src.lunar_gravity_assist
	cd $(PROJ_DIR) && $(PYTHON) -m src.differential_corrector

interactive:
	cd $(PROJ_DIR) && $(PYTHON) -m src.interactive

clean:
	@echo "=== Cleaning generated files ==="
	rm -f $(PROJ_DIR)/*.aux $(PROJ_DIR)/*.log $(PROJ_DIR)/*.out $(PROJ_DIR)/*.toc
	rm -f $(PROJ_DIR)/*.bbl $(PROJ_DIR)/*.blg $(PROJ_DIR)/*.bcf $(PROJ_DIR)/*.run.xml
	rm -f $(PROJ_DIR)/report.pdf
	rm -f $(PROJ_DIR)/data/*.pdf $(PROJ_DIR)/data/*.png $(PROJ_DIR)/data/*.mp4
	rm -f $(PROJ_DIR)/data/*.json $(PROJ_DIR)/data/*.csv $(PROJ_DIR)/data/*.npz
	rm -rf $(PROJ_DIR)/data/anim_frames
