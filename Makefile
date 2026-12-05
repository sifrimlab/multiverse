# Makefile for the Multi-verse project

# Keep state in the project directory for local development.
# MULTIVERSE_STATE_DIR can be overridden from the environment to point elsewhere.
export MULTIVERSE_STATE_DIR ?= $(CURDIR)

# Observability host ports (.env overrides; high defaults for shared servers).
MLFLOW_PORT ?= 25000
OPTUNA_PORT ?= 28080
STREAMLIT_PORT ?= 28501
MLFLOW_TRACKING_URI ?= http://localhost:$(MLFLOW_PORT)
-include .env
export MLFLOW_PORT OPTUNA_PORT STREAMLIT_PORT MLFLOW_TRACKING_URI

# --- Dependency Management ---

.PHONY: install
install:
	@echo "Installing dependencies using uv..."
	uv sync --group dev

.PHONY: install-docker
install-docker:
	@echo "Installing dependencies using uv (including Docker support)..."
	uv sync --group dev --extra docker

.PHONY: init
init:
	@echo "Initializing the state root..."
	uv run multiverse init

.PHONY: setup
setup:
	@echo "Installing GUI and host-evaluation dependencies..."
	uv sync --group dev --extra eval

.PHONY: setup-docker
setup-docker:
	@echo "Installing GUI/local-runner dependencies with Docker support..."
	uv sync --group dev --extra eval --extra docker

.PHONY: setup-ml-legacy
setup-ml-legacy:
	@echo "Installing the legacy host ML stack..."
	uv sync --group dev --extra eval --extra ml-legacy

.PHONY: setup-services
setup-services:
	@echo "Installing host-native observability services..."
	uv sync --group dev --extra services

.PHONY: gui
gui:
	@echo "Starting Multiverse GUI (Streamlit) on port $(STREAMLIT_PORT)..."
	@pid=$$(lsof -tiTCP:$(STREAMLIT_PORT) -sTCP:LISTEN 2>/dev/null); \
	if [ -n "$$pid" ]; then \
		echo "Stopping existing listener on port $(STREAMLIT_PORT) (pid $$pid)..."; \
		kill $$pid 2>/dev/null || true; \
		sleep 1; \
	fi
	uv run python -m streamlit run multiverse/gui_v2.py \
		--server.port $(STREAMLIT_PORT) \
		--server.address 0.0.0.0

# bootstrap: engine-neutral first-run initialisation after git clone.
# Installs control-plane deps, creates the state root, and registers built-in models.
# Container images are built separately for the selected execution backend.
.PHONY: bootstrap
bootstrap: install init register-models
	@echo ""
	@echo "Bootstrap complete."
	@echo "  Next steps:"
	@echo "    make register-all-datasets   # if datasets already exist in store/datasets/"
	@echo "    make setup                   # install GUI + host evaluation extras"
	@echo "    make setup-docker            # add Docker SDK support when using Docker"
	@echo "    make gui                     # launch the Streamlit GUI"

.PHONY: bootstrap-docker
bootstrap-docker: install-docker init register-models
	@echo "Docker bootstrap complete. Build model images with make build-all."

# Docker-free first-run path for an HPC login node. SIF images are built
# separately because large model environments can take substantial time.
.PHONY: preflight-apptainer
preflight-apptainer:
	@command -v uv >/dev/null 2>&1 || { echo "error: uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }
	@command -v apptainer >/dev/null 2>&1 || command -v singularity >/dev/null 2>&1 || { echo "error: apptainer or singularity is required on PATH" >&2; exit 1; }

.PHONY: bootstrap-apptainer
bootstrap-apptainer: preflight-apptainer install init register-models
	@echo ""
	@echo "Apptainer bootstrap complete."
	@echo "  Next steps:"
	@echo "    make build-sif slug=pca      # build one SIF from Singularity.def"
	@echo "    make build-sifs              # build SIFs for every built-in model"
	@echo "    make run-slurm               # run MANIFEST through Slurm + Apptainer"
	@echo "    make setup                   # optional GUI + host evaluation extras"

.PHONY: preflight-slurm
preflight-slurm: preflight-apptainer
	@command -v sbatch >/dev/null 2>&1 || { echo "error: sbatch is required for the Slurm backend" >&2; exit 1; }
	@command -v sacct >/dev/null 2>&1 || { echo "error: sacct is required for Slurm job polling" >&2; exit 1; }
	@command -v scancel >/dev/null 2>&1 || { echo "error: scancel is required for Slurm cancellation" >&2; exit 1; }

# register-all-datasets: batch-register every dataset.yaml found under store/datasets/.
# Safe to re-run; uses --update to refresh existing registry rows.
.PHONY: register-all-datasets
register-all-datasets:
	@echo "Scanning store/datasets/ for dataset.yaml manifests..."
	@found=0; failed=0; \
	for yaml in store/datasets/*/dataset.yaml; do \
		[ -f "$$yaml" ] || continue; \
		slug=$$(basename $$(dirname "$$yaml")); \
		echo "  → registering '$$slug'"; \
		if ! uv run multiverse data register --slug "$$slug" --update; then failed=$$((failed + 1)); fi; \
		found=$$((found + 1)); \
	done; \
	echo "Done — $$found dataset(s) processed, $$failed failed."; \
	[ "$$failed" -eq 0 ]

# --- Docker Image Builds ---
# Dockerfiles live under docker-env/; build context is the repository root
# (COPY multiverse, docker-env/environment-*.yml, config_alldatasets.json).
# Images use micromamba + conda env YAML. GPU envs target linux/amd64 (pytorch::pytorch-cuda=12.1).

DOCKER_ENV ?= docker-env
DOCKER_BUILD_FLAGS ?=

.PHONY: build-all
build-all: build-pca build-multivi build-mowgli build-mofa build-mofa-cpu build-cobolt build-totalvi build-evaluate
	@echo "All model and evaluation images built."

.PHONY: build-pca
build-pca:
	@echo "Building PCA image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/pca/container/Dockerfile -t multiverse-pca:1.0.0 .

.PHONY: build-multivi
build-multivi:
	@echo "Building MultiVI image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/multivi/container/Dockerfile -t multiverse-multivi:1.0.0 .

.PHONY: build-mowgli
build-mowgli:
	@echo "Building Mowgli image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/mowgli/container/Dockerfile -t multiverse-mowgli:1.0.0 .

.PHONY: build-mofa
build-mofa:
	@echo "Building MOFA image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/mofa/container/Dockerfile -t multiverse-mofa:1.0.0 .

.PHONY: build-mofa-cpu
build-mofa-cpu:
	@echo "Building MOFA-CPU image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/mofa-cpu/container/Dockerfile -t multiverse-mofa-cpu:1.0.0 .

.PHONY: build-cobolt
build-cobolt:
	@echo "Building Cobolt image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/cobolt/container/Dockerfile -t multiverse-cobolt:1.0.0 .

.PHONY: build-totalvi
build-totalvi:
	@echo "Building TotalVI image..."
	docker build $(DOCKER_BUILD_FLAGS) -f store/models/totalvi/container/Dockerfile -t multiverse-totalvi:1.0.0 .

.PHONY: build-evaluate
build-evaluate:
	@echo "Building evaluation image..."
	docker build $(DOCKER_BUILD_FLAGS) -f $(DOCKER_ENV)/evaluation.Dockerfile -t multiverse-evaluate:1.0.0 -t multiverse-evaluate:latest .


# --- Observability Services ---

.PHONY: services-up
services-up:
	@echo "Starting MLflow and Optuna dashboard services..."
	docker compose up -d mlflow optuna-ui
	@echo "MLflow  → http://localhost:$(MLFLOW_PORT)"
	@echo "Optuna  → http://localhost:$(OPTUNA_PORT)"

.PHONY: services-down
services-down:
	@echo "Stopping observability services..."
	docker compose down

.PHONY: status
status:
	docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"

# Docker-free foreground service targets. Run these in separate terminals.
OPTUNA_STORAGE ?= sqlite:///$(CURDIR)/optuna.db

.PHONY: mlflow-host
mlflow-host:
	uv run --extra services mlflow server --host 0.0.0.0 --port "$(MLFLOW_PORT)"

.PHONY: optuna-host
optuna-host:
	uv run --extra services optuna-dashboard "$(OPTUNA_STORAGE)" --host 0.0.0.0 --port "$(OPTUNA_PORT)"


# --- Orchestrator Runner ---

# Define some default paths for the runner
# Users should override these as needed
INPUT_DIR ?= ./sample_data/input
OUTPUT_DIR ?= ./results
MODELS_TO_RUN ?= pca multivi mowgli
CONFIG_FILE ?= config_alldatasets.json
MANIFEST ?= run_manifest.yaml
SIF_METHOD ?=
SIF_OUTPUT_DIR ?=
SIF_FORCE ?=
ACCEPT_DEGRADED ?=

.PHONY: run
run:
	@echo "Running multiverse benchmark from manifest..."
	@if [ -n "$(BACKEND)" ]; then \
		uv run multiverse run --backend "$(BACKEND)" --output "$(OUTPUT_DIR)" --manifest "$(MANIFEST)"; \
	else \
		uv run multiverse run --output "$(OUTPUT_DIR)" --manifest "$(MANIFEST)"; \
	fi

.PHONY: run-slurm
run-slurm: preflight-slurm
	@echo "Submitting MANIFEST to Slurm + Apptainer (frozen jobs; collect with 'multiverse hpc collect --workdir $(OUTPUT_DIR)')..."
	uv run multiverse hpc submit "$(MANIFEST)" --workdir "$(OUTPUT_DIR)" --scheduler slurm \
		$(if $(ACCEPT_DEGRADED),--accept-degraded) $(SLURM_ARGS)

.PHONY: benchmark
benchmark:
	@echo "Running Multi-verse benchmark from manifest..."
	uv run multiverse run --output $(OUTPUT_DIR) --manifest $(MANIFEST)

.PHONY: test
test:
	@echo "Running tests..."
	uv run pytest

.PHONY: clean
clean:
	@echo "Cleaning up output directory..."
	rm -rf $(OUTPUT_DIR)

.PHONY: register
register:
	@if [ -n "$(slug)" ]; then \
		echo "Registering dataset slug $(slug)"; \
		uv run multiverse data register --slug "$(slug)"; \
	elif [ -n "$(manifest)" ]; then \
		echo "Registering manifest $(manifest)"; \
		uv run multiverse data register --manifest "$(manifest)"; \
	else \
		echo "Usage: make register slug=<dataset-slug> OR make register manifest=/path/to/dataset.yaml"; \
		exit 1; \
	fi

.PHONY: register-model
register-model:
	@if [ -n "$(slug)" ]; then \
		echo "Registering model slug $(slug)"; \
		uv run multiverse model register --slug "$(slug)"; \
	elif [ -n "$(manifest)" ]; then \
		echo "Registering model manifest $(manifest)"; \
		uv run multiverse model register --manifest "$(manifest)"; \
	else \
		echo "Usage: make register-model slug=<model-slug> OR make register-model manifest=/path/to/model.yaml"; \
		exit 1; \
	fi

.PHONY: build-sif
build-sif:
	@[ -n "$(slug)" ] || { echo "Usage: make build-sif slug=<model-slug> [FROM_DIGEST=name@sha256:...] [SIF_METHOD=oci-digest|def-file|docker-daemon] [SIF_OUTPUT_DIR=/path] [SIF_FORCE=1]" >&2; exit 1; }
	@args="--slug $(slug)"; \
	if [ -n "$(FROM_DIGEST)" ]; then args="$$args --from-digest $(FROM_DIGEST)"; fi; \
	if [ -n "$(SIF_METHOD)" ]; then args="$$args --method $(SIF_METHOD)"; fi; \
	if [ -n "$(SIF_OUTPUT_DIR)" ]; then args="$$args --output-dir $(SIF_OUTPUT_DIR)"; fi; \
	if [ -n "$(SIF_FORCE)" ]; then args="$$args --force"; fi; \
	uv run multiverse model build-sif $$args

.PHONY: build-sifs
build-sifs: preflight-apptainer
	@found=0; failed=0; \
	for yaml in store/models/*/model.yaml; do \
		[ -f "$$yaml" ] || continue; \
		slug=$$(basename $$(dirname "$$yaml")); \
		echo "  → building SIF for '$$slug'"; \
		args="--slug $$slug"; if [ -n "$(SIF_METHOD)" ]; then args="$$args --method $(SIF_METHOD)"; fi; \
		if [ -n "$(SIF_OUTPUT_DIR)" ]; then args="$$args --output-dir $(SIF_OUTPUT_DIR)"; fi; \
		if [ -n "$(SIF_FORCE)" ]; then args="$$args --force"; fi; \
		if ! uv run multiverse model build-sif $$args; then failed=$$((failed + 1)); fi; \
		found=$$((found + 1)); \
	done; \
	echo "Done — $$found SIF build(s) processed, $$failed failed."; \
	[ "$$failed" -eq 0 ]

.PHONY: register-models
register-models:
	@echo "Scanning store/models/ for model.yaml manifests..."
	@found=0; failed=0; \
	for yaml in store/models/*/model.yaml; do \
		[ -f "$$yaml" ] || continue; \
		slug=$$(basename $$(dirname "$$yaml")); \
		echo "  → registering '$$slug'"; \
		if ! uv run multiverse model register --slug "$$slug"; then failed=$$((failed + 1)); fi; \
		found=$$((found + 1)); \
	done; \
	echo "Done — $$found model(s) processed, $$failed failed."; \
	[ "$$failed" -eq 0 ]
