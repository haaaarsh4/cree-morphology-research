PY ?= $(HOME)/cree-venv/bin/python

.PHONY: help gold tokens induced granularity questions reuse gold-audit bench models summary paper manifest site test check reproduce clean

help:
	@echo "make gold       rebuild data/gold from the FST"
	@echo "make induced    rebuild the dictionary-free E16-E19 artefacts"
	@echo "make granularity rebuild and train the E20 granularity controls"
	@echo "make models     train every arm x 3 seeds (hours)"
	@echo "make summary    rebuild every result table"
	@echo "make questions  rebuild the E21 discover/reuse/benefit audit"
	@echo "make reuse      rebuild and train the E22 repair vocabularies"
	@echo "make gold-audit the E23 relaxed-analyser audit of the strict gold"
	@echo "make paper      regenerate the paper's figures and tables from results"
	@echo "make site       serve website/ at 127.0.0.1:4180 with clean URLs"
	@echo "make manifest   rehash all text artefacts"
	@echo "make test       run the invariant test suite"
	@echo "make check      verify the released state end to end"
	@echo "make reproduce  everything, from raw data to manifest"

gold:
	$(PY) cree_morphology/datasets/build_gold_dataset.py

tokens:
	$(PY) cree_morphology/tokenization/build_morph_vocab.py
	$(PY) cree_morphology/tokenization/vocab_budget.py --build
	$(PY) cree_morphology/tokenization/allomorph_vocab.py
	$(PY) cree_morphology/language_model/verified_text.py --build

induced:
	$(PY) cree_morphology/tokenization/unsupervised_structure.py --induce
	$(PY) cree_morphology/tokenization/unsupervised_structure.py --pcf
	$(PY) cree_morphology/tokenization/unsupervised_structure.py --probe --arm standard
	$(PY) cree_morphology/tokenization/unsupervised_structure.py --probe --arm standard4096

granularity:
	$(PY) cree_morphology/tokenization/vocab_budget.py --calibrate
	$(PY) cree_morphology/tokenization/unsupervised_structure.py --induce-fert
	bash scripts/run_granularity.sh
	bash scripts/run_granularity_power.sh
	$(PY) cree_morphology/tokenization/vocab_budget.py --audit

models:
	bash scripts/reproduce_all.sh

summary:
	$(PY) cree_morphology/evaluation/benchmark_eval.py --aggregate
	$(PY) cree_morphology/analysis/summarise_models.py
	$(PY) cree_morphology/tokenization/vocab_budget.py --audit
	$(PY) cree_morphology/analysis/granularity_summary.py
	$(PY) cree_morphology/analysis/next_steps_summary.py

questions:
	$(PY) cree_morphology/analysis/three_questions.py

gold-audit:
	$(PY) cree_morphology/analysis/relaxed_analyser.py

reuse:
	$(PY) cree_morphology/experiments/reuse/reuse_repair.py --build
	$(PY) cree_morphology/experiments/reuse/reuse_repair.py --intrinsic
	bash scripts/run_reuse_repair.sh
	bash scripts/run_reuse_power.sh
	$(PY) cree_morphology/experiments/reuse/reuse_repair.py --summary
	$(PY) cree_morphology/experiments/reuse/reuse_swap.py --build
	bash scripts/run_reuse_swap.sh
	$(PY) cree_morphology/experiments/reuse/reuse_swap.py --summary

paper:
	$(PY) cree_morphology/analysis/three_questions.py
	$(PY) cree_morphology/reporting/make_paper_figures.py
	$(PY) cree_morphology/reporting/make_paper_tables.py

manifest:
	$(PY) cree_morphology/checks/make_manifest.py

site:
	python3 website/serve.py 4180

test:
	$(PY) -m unittest discover -s tests -v

check:
	bash scripts/check_release.sh

reproduce:
	bash scripts/reproduce_all.sh

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
