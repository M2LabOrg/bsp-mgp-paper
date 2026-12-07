# Reproducible LaTeX & arXiv source packaging Makefile for BSP-MGP
# Targets:
#   make all        - compile main.pdf and supplement.pdf (requires pdflatex + bibtex)
#   make main       - compile main.pdf and main.bbl
#   make supplement - compile supplement.pdf and supplement.bbl (builds main first: the supplement
#                     resolves main-paper equation numbers from main.aux via xr-hyper)
#   make arxiv      - package clean arXiv tarballs into ../dist/ (auto-includes .bbl if built)
#   make clean      - remove auxiliary LaTeX build artifacts

LATEX  := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX := bibtex

.PHONY: all main supplement arxiv clean

all: main supplement

main: main.tex refs.bib
	$(LATEX) main.tex
	$(BIBTEX) main
	$(LATEX) main.tex
	$(LATEX) main.tex

supplement: main supplement.tex refs.bib
	$(LATEX) supplement.tex
	$(BIBTEX) supplement
	$(LATEX) supplement.tex
	$(LATEX) supplement.tex

arxiv:
	@mkdir -p ../dist
	@if [ -f main.bbl ]; then \
		tar -czf ../dist/arxiv_bsp_mgp.tar.gz main.tex main.bbl refs.bib figures/fig1_coverage_calibration.png figures/fig2_extreme_tail_exceedance.png figures/fig3_halo_seam_and_scaling.png figures/fig4_conus_precip_application.png figures/fig5_ghcn_conus_202301.png figures/fig6_ghcn_ca_ar_and_reliability.png; \
		echo "Packed ../dist/arxiv_bsp_mgp.tar.gz (with main.bbl for arXiv AutoTeX)"; \
	else \
		tar -czf ../dist/arxiv_bsp_mgp.tar.gz main.tex refs.bib figures/fig1_coverage_calibration.png figures/fig2_extreme_tail_exceedance.png figures/fig3_halo_seam_and_scaling.png figures/fig4_conus_precip_application.png figures/fig5_ghcn_conus_202301.png figures/fig6_ghcn_ca_ar_and_reliability.png; \
		echo "Packed ../dist/arxiv_bsp_mgp.tar.gz (source bundle; run 'make main && make arxiv' to embed main.bbl before arXiv upload)"; \
	fi
	@if [ ! -f main.aux ]; then \
		echo "main.aux not found: run 'make supplement' first (the supplement cross-references main via xr-hyper)"; exit 1; \
	fi
	@if [ -f supplement.bbl ]; then \
		tar -czf ../dist/arxiv_bsp_mgp_supplement.tar.gz supplement.tex supplement.bbl refs.bib main.aux figures/figS1_wbd_huc2_and_folds.png; \
		echo "Packed ../dist/arxiv_bsp_mgp_supplement.tar.gz (with supplement.bbl)"; \
	else \
		tar -czf ../dist/arxiv_bsp_mgp_supplement.tar.gz supplement.tex refs.bib main.aux figures/figS1_wbd_huc2_and_folds.png; \
		echo "Packed ../dist/arxiv_bsp_mgp_supplement.tar.gz (source bundle)"; \
	fi

clean:
	rm -f *.aux *.log *.out *.blg *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz
