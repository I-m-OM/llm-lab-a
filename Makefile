PYTHON ?= python

.PHONY: test lint live hooks

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

# Spends real API credit. LAB_LIVE is set inside that one Python process only.
live:
	$(PYTHON) -m llm_lab_a.live

hooks:
	git config core.hooksPath .githooks
