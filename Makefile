PY := .venv/Scripts/python.exe
ifeq ($(OS),)
PY := .venv/bin/python
endif

.PHONY: install api agent console evals latency lint reset clean

install:
	python -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[api,dev]"

api:                    ## run the mock reservation API on :8000
	$(PY) -m uvicorn app:app --host 0.0.0.0 --port 8000

agent:                  ## run the voice agent against a LiveKit room
	$(PY) main.py dev

console:                ## talk to the agent in the terminal, no room needed
	$(PY) main.py console

evals:                  ## run the seven standard scenarios, rewrite the results table
	$(PY) evals/run_evals.py

lint:
	$(PY) -m ruff check luma_agent evals
	$(PY) -m ruff format --check luma_agent evals

latency:                ## summarise end-of-speech to first-audio from real calls
	$(PY) evals/latency_report.py

reset:                  ## reset the mock API between demo takes
	curl -s -X POST http://localhost:8000/admin/reset

clean:
	rm -rf logs evals/results __pycache__ luma_agent/__pycache__
