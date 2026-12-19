PY ?= python
export PYTHONPATH := src:.

.PHONY: install test smoke data evalset retrieval-sweep full-eval serve

install:            ## core + dev deps (add ,ml,llm,api for the real pipeline)
	pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

smoke:              ## offline end-to-end run on the 12-doc sample corpus
	$(PY) -m evals.harness --config configs/sample.yaml

data:               ## download questions + 1 slice each of slack/confluence/jira
	$(PY) scripts/download_data.py --sources slack confluence jira --max-slices 1
	$(PY) scripts/inspect_data.py

evalset:
	$(PY) scripts/build_eval_set.py --sources slack confluence jira --n 200

retrieval-sweep:    ## retrieval-only metrics for every experiment (free, fast)
	$(PY) -m evals.sweep configs/experiments/*.yaml --no-generate

full-eval:          ## generation + LLM judge on the current best config (costs API tokens)
	$(PY) -m evals.harness --config configs/base.yaml --judge

serve:
	uvicorn app.api:app --reload
