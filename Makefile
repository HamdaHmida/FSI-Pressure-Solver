SHELL := /bin/bash
PYTHON ?= python
ENV    ?= fsilp

.PHONY: install test test-all lint check figures

install:
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

test:
	$(PYTHON) -m pytest -v

test-all:
	$(PYTHON) -m pytest -v -m ""

lint:
	ruff check .

check: lint test

figures:
	$(PYTHON) scripts/make_figures.py
