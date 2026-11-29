# RingGuard tasks. On Windows without make, use: .\scripts\tasks.ps1 <target>
PY ?= python

.PHONY: setup lint test pipeline eval readme readme-check demo api dashboard clean

setup:            ## install pinned dependencies
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest -q

pipeline:         ## data -> features/rules -> model -> rings -> fingerprint
	$(PY) -m src.pipeline

eval:             ## model-risk metrics, adversarial robustness, README metrics (needs pipeline)
	$(PY) -m src.report_model_risk
	$(PY) -m src.adversarial
	$(PY) -m src.report_readme

readme:
	$(PY) -m src.report_readme

readme-check:     ## fail if README metrics differ from the committed reports
	$(PY) -m src.report_readme --check

demo: pipeline eval  ## everything from scratch; then run `make api` / `make dashboard`
	@echo "Demo data ready. Start the API with 'make api' and the dashboard with 'make dashboard'."

api:
	$(PY) -m uvicorn app.api:app --port 8000

dashboard:
	$(PY) -m streamlit run app/dashboard.py

clean:            ## remove generated data and models (reports are kept: they are committed)
	rm -rf data/*.parquet data/*.json data/*.txt data/*.db models
