.DEFAULT_GOAL := help
RUN := uv run

help:  ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

install:  ## Create the virtual environment with every extra (dev, tracking, notebooks)
	uv sync --extra dev --extra tracking --extra notebooks

build:  ## Download the data and model, then build the index
	$(RUN) fashion-search build

serve:  ## Start the API and demo page on http://127.0.0.1:8000
	$(RUN) fashion-search serve

demo:  ## Run the three queries from the brief on the command line
	$(RUN) fashion-search search "I need an outfit to go to the beach this summer"
	$(RUN) fashion-search search "Rain jacket for a 6-year-old under \$$40"
	$(RUN) fashion-search search "What should I wear to a fall wedding as a guest?"

check: lint test  ## Lint, type-check and test

lint:  ## ruff and mypy --strict
	$(RUN) ruff check src tests scripts notebooks
	$(RUN) ruff format --check src tests scripts notebooks
	$(RUN) mypy

test:  ## Run the test suite with coverage
	$(RUN) pytest --cov=fashion_search --cov-report=term-missing:skip-covered

evaluate:  ## Compare every variant with the keyword baseline; writes docs/evaluation.md
	$(RUN) fashion-search evaluate

experiments:  ## Sensitivity checks; writes docs/experiments.md
	$(RUN) python scripts/experiments.py

track:  ## Log every pipeline version to MLflow and write docs/dashboard.html
	$(RUN) fashion-search track

trial:  ## Compare embedding models against keyword search, e.g. make trial MODELS=minilm,bge-small
	$(RUN) fashion-search track --models $(MODELS)

notebooks:  ## Re-run both exploration notebooks and save their outputs
	$(RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

mlflow:  ## Browse tracked runs on http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db --port 5000

benchmark:  ## HTTP latency at 1, 8 and 32 concurrent clients (server must be running)
	$(RUN) python scripts/benchmark.py

diagrams:  ## Render docs/diagrams/*.svg to PNG, PDF and JPEG (needs Google Chrome)
	./scripts/render_diagrams.sh

docker:  ## Build the container image
	docker build -t semantic-fashion-search .

docker-run:  ## Run the container, building the index into a volume on first start
	docker run --rm -p 8000:8000 -v fashion-data:/data semantic-fashion-search

clean:  ## Remove caches (keeps data/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build

.PHONY: help install build serve demo check lint test evaluate experiments track trial notebooks mlflow benchmark diagrams docker docker-run clean
