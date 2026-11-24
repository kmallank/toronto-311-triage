# One command per step. Override the interpreter with `make PY=python3 ...`.
PY ?= .venv/bin/python

.PHONY: install catalog index run eval test

install:            ## create venv + install package in editable mode
	python3.11 -m venv .venv && $(PY) -m pip install -e ".[dev]"

catalog:            ## raw CSV(s) in data/raw/ -> data/catalog.json (keeps existing descriptions)
	$(PY) -m triage.build_catalog

index:              ## data/catalog.json -> ChromaDB index in data/chroma/
	$(PY) -m triage.build_index

run:                ## make run Q="there's a huge pothole on Queen St"
	$(PY) -m triage.cli "$(Q)"

eval:               ## baseline vs retrieval vs RAG agent -> eval/results/
	$(PY) eval/run_eval.py

test:
	$(PY) -m pytest -q
