# Model Registration

This reference explains how containerized models are registered in the Multiverse catalog (`<state_root>/catalog/events.jsonl`) and materialized for **Docker** and **Apptainer / Slurm** execution. Researchers running built-in models do not normally need this page (`make bootstrap-docker` and `make bootstrap-apptainer` register all seven built-in models automatically).

---

## What Registration Does

Registration validates `store/models/<slug>/model.yaml` (and its hyperparameter JSON schema) and appends an immutable, hash-chained `model_registered` event to `<state_root>/catalog/events.jsonl`. Re-registering an unchanged manifest is a safe no-op (nothing is appended). When an Apptainer `.sif` is built or pulled, a `sif_materialized` event binds the `.sif` path, its runtime SHA-256, and (when pulled by digest) its `built_from` OCI digest into the same catalog log.

```mermaid
flowchart LR
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a

    MY["model.yaml<br/>contract_version: 2.0.0"]:::control --> REG["multiverse model register"]:::control
    HS["hyperparameters.schema.json"]:::control --> REG
    REG --> CAT[("catalog/events.jsonl<br/>Hash-Chained Catalog Log")]:::truth

    CAT --> UI["GUI Configure<br/>Compatibility Matrix & Typed Forms"]:::control
    CAT --> DB["multiverse model build<br/>-> Docker Image"]:::docker
    CAT --> SB["multiverse model build-sif<br/>-> Apptainer .sif + sif_materialized"]:::hpc
```

---

## Model Package Layout

```text
store/models/<slug>/
  model.yaml
  hyperparameters.schema.json
  container/
    Dockerfile          # Docker build recipe (micromamba + multiverse[worker])
    Singularity.def     # Docker-free Apptainer build recipe
    environment.yml     # Conda / micromamba dependency lock
    run.py              # Contract v2 entrypoint reading MVR_* paths
```

---

## Registering & Inspecting Models

From the CLI (or Makefile):

```bash
# Register one built-in model by slug:
make register-model slug=pca
uv run multiverse model register --slug pca

# Register from an explicit model.yaml path (and optionally build its Docker image):
uv run multiverse model register --manifest /path/to/model.yaml
uv run multiverse model register --slug pca --build

# Bind an existing pre-built SIF file explicitly (stamped degraded unless built from an OCI digest):
uv run multiverse model register --slug pca --set-sif-path /scratch/sifs/pca-1.0.0.sif

# List catalog entries and verify hash-chain integrity:
uv run multiverse catalog list
uv run multiverse catalog list --provisional
uv run multiverse catalog verify
```

You can also register a model directly in the Streamlit GUI under **Catalog → Register a dataset or model** (either from a `model.yaml` path or via **model from fields**).

---

## `model.yaml` Schema

At least one of `runtime` (Docker) or `apptainer` must be present; all built-in models declare **both** so the same model package works seamlessly on Docker workstations and Docker-free HPC clusters.

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Human-readable display name in GUI and reports (e.g. `PCA`, `MultiVI`). |
| `version` | yes | Semantic version of the model package (e.g. `1.0.0`). |
| `contract_version` | yes | Container I/O contract version (`2.0.0` for Contract v2; `1.0.0` runs in degraded `v1-compat` mode). |
| `contract_status` | recommended | `v2-provisional` for Contract v2 packages (`ADR 0004 Q2`); tracked in the catalog and stamped into promoted bundles. |
| `supported_omics` | yes | Required modality slugs (`rna`, `atac`, `adt`), **or** `["any"]` for modality-agnostic models (do not mix `"any"` with specific modalities). |
| `runtime.image` | Docker | Image reference for Docker execution (e.g. `multiverse-pca:1.0.0` or `ghcr.io/lab/pca@sha256:...`). |
| `build.context` | optional | Docker build context relative to `model.yaml` (typically `../../..` for repository root). |
| `build.dockerfile` | optional | Dockerfile path relative to `build.context`. |
| `apptainer.build_from` | optional | Preferred local SIF build method when no OCI digest is supplied (`def_file` or `docker_daemon`). |
| `apptainer.def_file` | optional | Repo-relative path to `Singularity.def` (used by `model build-sif --method def-file`). |
| `apptainer.sif_path` | optional | Explicit `.sif` path (normally recorded in the catalog via `multiverse model build-sif`). |
| `apptainer.gpu_required` | optional | Boolean (`default: false`); requests `--nv` GPU passthrough under Apptainer when `gpu: true`. |
| `hyperparameters_schema` | recommended | Repo-relative path to JSON Schema (Draft 2020-12) for GUI forms, defaults, and sweep ranges. |
| `preprocessing` | optional | Default preprocessing settings (`n_top_genes`, `normalization_target_sum`, `log_normalization`, `scale`), overridable per job in `run_manifest.yaml`. |
| `resources` | optional | Default `memory_limit` (e.g. `"16g"`) and `gpu` boolean used by `PlanService` and `AdmissionPreview`. |

### Dual-Runtime Example (`store/models/pca/model.yaml`)

```yaml
name: PCA
version: 1.0.0
contract_version: 2.0.0
contract_status: v2-provisional
supported_omics:
  - any
runtime:
  image: multiverse-pca:1.0.0
hyperparameters_schema: store/models/pca/hyperparameters.schema.json
build:
  context: ../../..
  dockerfile: store/models/pca/container/Dockerfile
apptainer:
  build_from: def_file
  def_file: store/models/pca/container/Singularity.def
  gpu_required: false
```

### Preprocessing & Modality-Agnostic Rules

- **Two-tier preprocessing**: Defaults in `model.yaml:preprocessing` are merged with per-job `jobs[].preprocessing` overrides and delivered inside `/run/job_spec.json`.
- **Modality-agnostic models (`supported_omics: ["any"]`)**: Matches every dataset in the **Configure** compatibility matrix. Mixing `"any"` with concrete modalities (e.g. `["any", "rna"]`) is rejected at registration time.

---

## Hyperparameter JSON Schema

Each property in `hyperparameters.schema.json` renders a typed control in **Configure**, provides schema defaults injected into `/run/job_spec.json`, and determines canonical SPEC-01 serialization types (`integer` vs. canonical decimal string for `number`):

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "PCA Hyperparameters",
  "type": "object",
  "properties": {
    "n_components": {
      "type": "integer",
      "minimum": 2,
      "maximum": 200,
      "default": 50,
      "x-sweepable": true
    },
    "device": {
      "type": "string",
      "enum": ["cpu", "cuda", "cuda:0"],
      "default": "cpu"
    }
  },
  "additionalProperties": false
}
```

---

## Building Docker Images & Apptainer SIFs

### Docker Images

```bash
make build-pca
# or via the canonical CLI:
uv run multiverse model build --slug pca
```

### Apptainer SIFs

1. **Strict publication provenance (derived from an OCI digest, `ADR 0002`)**:
   ```bash
   uv run multiverse model build-sif --slug pca --from-digest ghcr.io/lab/multiverse-pca@sha256:<64-hex>
   ```
   Pulls into `<state_root>/apptainer/sif/<digest>.sif` and records `built_from = sha256:<64-hex>` (Grade 4, strict-admissible).
2. **Docker-free definition file or local Docker daemon build (degraded provenance, Grade 3)**:
   ```bash
   make build-sif slug=pca SIF_OUTPUT_DIR=/scratch/sifs
   # or convert from a local Docker daemon image:
   uv run multiverse model build-sif --slug pca --method docker-daemon --output-dir /scratch/sifs
   ```
   *(Set `MULTIVERSE_SIF_DIR=/scratch/<project>/sifs` on shared HPC filesystems to keep large `.sif` binaries out of small home/data quotas.)*

---

## Common Issues

| Symptom | Likely Cause | What to Do |
|---|---|---|
| `multiverse dev` warns about missing `contract_status` | Contract v2 models must declare provisional marker (`ADR 0004 Q2`). | Add `contract_status: v2-provisional` alongside `contract_version: 2.0.0`. |
| Model has no parameter controls in GUI | `hyperparameters_schema` path wrong or invalid JSON. | Run `uv run multiverse dev store/models/<slug>` to validate schema and paths. |
| Model never shows `Compatible` | `supported_omics` uses non-canonical modality names. | Use canonical lowercase slugs (`rna`, `atac`, `adt`) or `["any"]`. |
| Apptainer pre-flight refuses model | No SIF materialized and no OCI digest pinned. | Build via `make build-sif slug=<slug>` or **Catalog → Build Apptainer SIFs**. |
