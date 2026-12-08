.PHONY: install ingest serve eval eval-retrieval test

install:
	python -m venv .venv && .venv/bin/pip install -r requirements.txt

ingest:
	python -m app.ingest --reset

serve:
	uvicorn app.main:app --reload --port 8000

eval-retrieval:
	python -m eval.run_eval

eval:
	python -m eval.run_eval --with-llm

test:
	pytest -q
