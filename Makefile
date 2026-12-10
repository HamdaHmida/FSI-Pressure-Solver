SHELL := /bin/bash
MAMBA ?= $(shell command -v micromamba || echo $(HOME)/.local/bin/micromamba)
ENV   := fsilp
RUN   := MAMBA_ROOT_PREFIX=$(HOME)/micromamba $(MAMBA) run -n $(ENV)

.PHONY: env lock test test-all lint check

env:
	@echo "Creating reproducible environment '$(ENV)' from environment.yml ..."
	@sed '/- pip:/,$$d' environment.yml > /tmp/fsilp_env_nopip.yml
	MAMBA_ROOT_PREFIX=$(HOME)/micromamba $(MAMBA) create -y -f /tmp/fsilp_env_nopip.yml
	$(RUN) pip install --no-deps --no-build-isolation -e .
	@rm -f /tmp/fsilp_env_nopip.yml

lock:
	MAMBA_ROOT_PREFIX=$(HOME)/micromamba $(MAMBA) env export -n $(ENV) --explicit > environment.lock.txt

test:
	$(RUN) pytest -v

test-all:
	$(RUN) pytest -v -m ""

lint:
	$(RUN) ruff check .

check: lint test
