# gsmq v2 -- reproducible pipeline (run inside the `gsmq` conda env of environment.yml, or any Python >= 3.11
# env with `pip install -e ".[figures,test]"`)
PY ?= python
# single-threaded BLAS: the GSM matrices are small; threaded BLAS only adds overhead and collapses under load
THREADS1 = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

.PHONY: test numbers examples figures demos docs slides all
test:            ## full test suite (theory, benchmarks, number-drift guard)
	$(THREADS1) $(PY) -m pytest -q
numbers: examples ## regenerate build/numbers_paper1.tex (LaTeX macros) from config/params.toml + examples
	$(PY) repro/paper_numbers.py
examples:        ## Paper-1 worked examples (inversion identifiability, joint thermometry)
	$(PY) repro/paper1/inversion_identifiability.py
	$(PY) repro/paper1/thermometry_joint.py
	$(PY) repro/paper1/inversion_ql6_prem.py
	$(PY) repro/paper1/fig05_dislocation.py
	$(PY) repro/paper1/fig_synth_inversion.py
figures: examples ## all Paper-1 figures -> build/fig0*.pdf (Figs 3 and 7 come from the examples)
	$(PY) repro/paper1/fig01_schematic.py
	$(PY) repro/paper1/fig02_one_spectrum.py
	$(PY) repro/paper1/fig02_readouts.py
	$(PY) repro/paper1/readouts_numbers.py
	$(PY) repro/paper1/fig04_narrow_kernel.py
	$(PY) repro/paper1/fig06_olivine_mantle.py
	$(PY) repro/paper1/fig08_bulk_example.py
	$(PY) repro/paper1/fig_data_to_potentials.py   # Fig. 5 (fitting the potentials) and build/numbers_datafit.tex
	cp build/fig_p1_inversion_identifiability.pdf build/fig03_identifiability.pdf
	cp build/fig_p1_thermometry.pdf build/fig07_thermometry.pdf
all: figures numbers paper2-numbers test
demos:           ## run every demo (demos/figs/)
	for f in demos/[0-9]*.py; do echo "== $$f"; $(THREADS1) $(PY) $$f > /dev/null || exit 1; done
docs:            ## regenerate docs/api.md from the docstrings and the landing page docs/index.html
	$(PY) docs/build_api.py
	$(PY) docs/build_index.py
slides:          ## concepts-and-method slide deck docs/slides/gsmq_concepts.pdf (needs Fira Sans and tectonic or xelatex)
	$(PY) docs/slides/make_slide_figs.py
	cd docs/slides && tectonic gsmq_concepts.tex
	cd docs/slides && for n in 3 8 13 20; do pdftoppm -png -scale-to-x 560 -scale-to-y -1 -f $$n -l $$n -singlefile gsmq_concepts.pdf thumbs/slide$$(printf %02d $$n); done   # landing-page cards (poppler)

.PHONY: paper2-figures paper2-numbers paper2 papers butler-digitize
butler-digitize: ## re-digitize Butler (2025) Fig. 4 from refs/reading/ggaf474.pdf -> data/butler2025_fig4_digitized.csv (needs poppler pdfimages)
	$(PY) repro/paper2/digitize_butler_fig4.py
paper2-figures:  ## all Paper-2 figures -> build/p2_fig0*.{pdf,png,json}
	for f in repro/paper2/fig0*.py; do echo "== $$f"; $(PY) $$f > /dev/null || exit 1; done
	$(PY) repro/paper2/geothermal_partition.py > /dev/null   # NZ-wide 2.3 + HS06 partition -> p2_fig10, numbers_p2_geothermal.tex
	$(PY) repro/paper2/robustness.py > build/log_p2_robustness.txt   # SI Table S2 (one-at-a-time ranges of config/p2_ranges.toml)
paper2-numbers: paper2-figures ## build/numbers_paper2.tex (macros) and build/p2_tableS1.tex from config + figure JSON
	$(PY) repro/paper2_numbers.py
	$(PY) repro/paper2_table_s1.py > /dev/null
paper2: paper2-numbers ## compile paper2/main.pdf and paper2/si/SI_main.pdf
	cd paper2 && pdflatex -interaction=nonstopmode main > /dev/null && bibtex main > /dev/null && pdflatex -interaction=nonstopmode main > /dev/null && pdflatex -interaction=nonstopmode main > build.log
	cd paper2/si && pdflatex -interaction=nonstopmode SI_main > /dev/null && bibtex SI_main > /dev/null && pdflatex -interaction=nonstopmode SI_main > /dev/null && pdflatex -interaction=nonstopmode SI_main > build.log
papers: paper1 paper2 ## both manuscripts and SIs

.PHONY: paper1-si paper1
paper1-si: examples ## Paper-1 SI tables/macros (sensitivity, methods, formula checks) -> build/p1_si_*
	$(PY) repro/paper1/si_methods_numbers.py
	$(PY) repro/paper1/si_sensitivity.py
	$(PY) repro/paper1/si_check_formulas.py
	$(PY) repro/paper1/si_models_checks.py
	$(PY) repro/paper1/si_models_figs.py
	$(PY) repro/paper1/si_composite.py
	$(PY) repro/paper1/si_solver_range.py > build/log_p1_si_solver.txt   # SI S3: dense vs secular, model range sweep
	$(PY) repro/paper1/si2_bipotential.py > /dev/null   # SI2 (bipotential theory): macros + figures
paper1: numbers paper1-si ## compile paper1/main.pdf and paper1/si/SI_main.pdf
	cd paper1 && pdflatex -interaction=nonstopmode main > /dev/null && bibtex main > /dev/null && pdflatex -interaction=nonstopmode main > /dev/null && pdflatex -interaction=nonstopmode main > build.log
	cd paper1/si && pdflatex -interaction=nonstopmode SI_main > /dev/null && bibtex SI_main > /dev/null && pdflatex -interaction=nonstopmode SI_main > /dev/null && pdflatex -interaction=nonstopmode SI_main > build.log
	cd paper1/si2 && pdflatex -interaction=nonstopmode SI2_main > /dev/null && bibtex SI2_main > /dev/null && pdflatex -interaction=nonstopmode SI2_main > /dev/null && pdflatex -interaction=nonstopmode SI2_main > build.log
