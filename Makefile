# ============================================================
# Makefile — Raccourcis pour le pipeline IRIS ML CI/CD
# ============================================================

.PHONY: all setup data preprocess train evaluate drift test clean pipeline dvc-init dvc-repro

# --- Setup ---
setup:
	python -m venv venv
	. venv/bin/activate && pip install -r requirements.txt

# --- DVC ---
dvc-init:
	dvc init
	mkdir -p /tmp/dvc-local-storage
	dvc remote add -d localstorage /tmp/dvc-local-storage

dvc-repro:
	dvc repro

dvc-metrics:
	dvc metrics show

dvc-dag:
	dvc dag

dvc-push:
	dvc push

dvc-pull:
	dvc pull

# --- Pipeline étape par étape ---
data:
	python src/load_data.py

preprocess: data
	python src/preprocess.py

train: preprocess
	python src/train.py

evaluate: train
	python src/evaluate.py

drift: evaluate
	python src/detect_drift.py

# --- Tests ---
test:
	python -m pytest tests/ -v --tb=short

test-data:
	python -m pytest tests/test_data.py -v

test-model:
	python -m pytest tests/test_model.py -v

# --- Pipeline complet ---
all: data preprocess train evaluate drift
	@echo "OK — Pipeline complet termine"

pipeline: all test
	@echo "OK — Pipeline + tests termines"

# --- Prefect ---
prefect-server:
	prefect server start

prefect-run:
	python flows/pipeline_flow.py

# --- Nettoyage ---
clean:
	rm -rf data/raw/*.csv
	rm -rf data/processed/*.csv data/processed/*.json
	rm -rf models/*.joblib
	rm -rf reports/*.json reports/*.html reports/*.png
	@echo "Artefacts nettoyes"

clean-all: clean
	rm -rf venv
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ flows/__pycache__
	rm -rf .pytest_cache
	@echo "Tout nettoye"