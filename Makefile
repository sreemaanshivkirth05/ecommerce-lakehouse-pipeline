# Common tasks. Run `make help` for the list.

SHELL := /bin/bash
INGEST_DATE ?= $(shell date +%F)
START ?= $(shell date -d '13 days ago' +%F 2>/dev/null || date -v-13d +%F)
END ?= $(shell date +%F)
DBT_DIR := dbt/ecommerce

export DBT_PROFILES_DIR := $(CURDIR)/$(DBT_DIR)

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: install
install: ## Install Python dependencies
	pip install -r requirements.txt

.PHONY: install-dev
install-dev: ## Install just what the test suite needs (no Airflow, no dbt)
	pip install -r requirements-dev.txt

.PHONY: up
up: ## Start the local stack (Airflow, MinIO, Postgres)
	docker compose up -d --build
	@echo "Airflow  http://localhost:8080  (admin / admin)"
	@echo "MinIO    http://localhost:9001  (minioadmin / minioadmin)"

.PHONY: down
down: ## Stop the stack and remove volumes
	docker compose down -v

.PHONY: logs
logs: ## Tail Airflow logs
	docker compose logs -f airflow

.PHONY: generate
generate: ## Land one partition of the six source feeds
	python -m src.generate_source_data --ingest-date $(INGEST_DATE)

.PHONY: backfill
backfill: ## Generate and process a date range: make backfill START=... END=...
	python -m src.generate_source_data --start $(START) --end $(END)
	python -m src.pipeline --start $(START) --end $(END)

.PHONY: pipeline
pipeline: ## Run raw -> bronze -> silver -> gold -> warehouse
	python -m src.pipeline --ingest-date $(INGEST_DATE)

.PHONY: pipeline-local
pipeline-local: ## Run the lake stages only, against a local directory
	STORAGE_BACKEND=local python -m src.pipeline --ingest-date $(INGEST_DATE) --skip-warehouse

.PHONY: dbt-run
dbt-run: ## Build the dbt staging and mart models
	cd $(DBT_DIR) && dbt run

.PHONY: dbt-test
dbt-test: ## Run every dbt test
	cd $(DBT_DIR) && dbt test

.PHONY: dbt-docs
dbt-docs: ## Generate and serve the dbt documentation site
	cd $(DBT_DIR) && dbt docs generate && dbt docs serve

.PHONY: test
test: ## Run the Python test suite
	STORAGE_BACKEND=local python -m pytest tests/ -v

.PHONY: bench
bench: ## Benchmark the pipeline stages
	STORAGE_BACKEND=local python -m scripts.benchmark --scales 2000 50000 250000

.PHONY: bench-engines
bench-engines: ## Compare the Gold engines on time and peak memory
	STORAGE_BACKEND=local python -m scripts.compare_engines --scale 500000

.PHONY: lint
lint: ## Lint with ruff
	ruff check src/ dags/ tests/

.PHONY: all
all: generate pipeline dbt-run dbt-test ## Full run, end to end

.PHONY: clean
clean: ## Remove local artefacts
	rm -rf .lake $(DBT_DIR)/target $(DBT_DIR)/logs .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
