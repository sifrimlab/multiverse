# Adding a Model

This how-to guides researchers and engineers adding a new integration method to Multiverse so it works out of the box in the GUI, CLI, **Docker**, and **Apptainer / Slurm**.

You have **two paths** depending on where you are starting from:

```mermaid
flowchart LR
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a

    P1["Path 1: Python Script<br/>def embed(input_path, params, seed)"]:::bio -->|multiverse model wrap| PKG
    P2["Path 2: Custom Container<br/>Dockerfile + Singularity.def + run.py"]:::control --> PKG

    PKG["Model Package<br/>store/models/{slug}/<br/>model.yaml (Contract v2)"]:::control --> DEV{"multiverse dev --run<br/>Host Lint & Fixture Test"}:::gate

    DEV -->|Pass| REG["multiverse model register"]:::control
    REG --> B_D["Docker Build<br/>multiverse model build"]:::docker
    REG --> B_A["Apptainer Build<br/>multiverse model build-sif"]:::hpc
```

---

## Path 1 (Fastest): Wrap a Python Script with `multiverse model wrap`

If you have a Python script exposing `embed(input_path, params, seed)` that reads a `MuData` file and returns a 2D NumPy array `(n_obs, k)`, Multiverse can generate the entire Contract v2 package for you:

```python
# my_method.py
import mudata as md
import numpy as np


def embed(input_path: str, params: dict, seed: int) -> np.ndarray:
    mdata = md.read_h5mu(input_path)
    n_dim = int(params.get("n_components", 16))
    rng = np.random.default_rng(seed)
    # Replace with your biological integration algorithm:
    return rng.normal(size=(mdata.n_obs, n_dim)).astype("float32")
```

Generate, validate, and test the model package in two commands:

```bash
uv run multiverse model wrap \
  --script my_method.py \
  --env requirements.txt \
  --name MyMethod \
  --omics rna,atac \
  --version 0.1.0 \
  --output store/models/my-method

# Lint Contract v2 compliance AND execute against a synthetic fixture dataset:
uv run multiverse dev store/models/my-method --run
```

`model wrap` supports both `requirements.txt` (`pip`) and `environment.yml` (`micromamba`) environments and emits a Contract v2 `run.py` adapter, `Dockerfile`, `hyperparameters.schema.json`, and `model.yaml`.

---

## Path 2: Author a Full Dual-Runtime Package (Docker + Apptainer)

For models with custom multi-language dependencies (e.g. PyTorch + CUDA, R/Bioconductor, custom C++ extensions), create a directory under `store/models/<slug>/`:

| File | Purpose |
|---|---|
| `store/models/<slug>/model.yaml` | Catalog metadata, Contract v2 version, Docker & Apptainer build wiring. |
| `store/models/<slug>/hyperparameters.schema.json` | JSON Schema (Draft 2020-12) powering GUI forms, defaults, and Optuna sweeps. |
| `store/models/<slug>/container/environment.yml` | Conda / micromamba dependency specification. |
| `store/models/<slug>/container/Dockerfile` | Docker build definition. |
| `store/models/<slug>/container/Singularity.def` | Docker-free Apptainer build definition for HPC clusters. |
| `store/models/<slug>/container/run.py` | Entrypoint reading `MVR_*` Contract v2 paths via `multiverse.worker`. |

### 1. Write `model.yaml` (Contract v2)

```yaml
name: HelloModel
version: 1.0.0
contract_version: 2.0.0
contract_status: v2-provisional
supported_omics:
  - rna
  - atac
runtime:
  image: multiverse-hello-model:1.0.0
hyperparameters_schema: store/models/hello-model/hyperparameters.schema.json
build:
  context: ../../..
  dockerfile: store/models/hello-model/container/Dockerfile
apptainer:
  build_from: def_file
  def_file: store/models/hello-model/container/Singularity.def
  gpu_required: false
```

### 2. Write `hyperparameters.schema.json`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "HelloModel Hyperparameters",
  "type": "object",
  "properties": {
    "latent_dimensions": {
      "type": "integer",
      "minimum": 2,
      "maximum": 128,
      "default": 20,
      "x-sweepable": true
    },
    "learning_rate": {
      "type": "number",
      "minimum": 0.00001,
      "maximum": 0.1,
      "default": 0.001,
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

### 3. Write `container/run.py`

Follow the `multiverse.worker` pattern in [Model Container Contract](MODEL_CONTAINER_CONTRACT.md#authoring-containers-with-multiverseworker):

- Read `/run/job_spec.json` (`load_job_spec()`) and seed all RNGs with `job_seeds(spec)`.
- Read `/input/eval/data.h5mu` (`load_input_mudata()`).
- Load any pretrained weights from `/input/assets/<name>` (`asset_path(name)`), never from live internet hub downloads (strict runs disable networking!).
- Write `/output/embeddings.h5` (`save_embeddings(latent, OUTPUT_DIR)`).

### 4. Stream Live Per-Epoch Telemetry (Optional)

If your model trains iteratively, use `EpochLogger` from `multiverse.worker` so epoch metrics write to `/output/metrics.jsonl` (crash-safe) and stream live to MLflow whenever reachable:

```python
from multiverse.worker import EpochLogger, OUTPUT_DIR

with EpochLogger(
    jsonl_path=f"{OUTPUT_DIR}/metrics.jsonl",
    run_name=f"{spec.get('dataset_slug', 'data')}-{spec['model_name']}",
) as ep:
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(...)
        ep.log(step=epoch, train_loss=train_loss)
```

Also write final summary scalars to `/output/metrics.json` (`{"model_metrics": {...}, "history": {...}}`) so Optuna sweeps and the Results view can inspect final numbers directly from the bundle.

---

## Validate, Register, and Build

```bash
# 1. Run the offline Contract v2 linter & host smoke test:
uv run multiverse dev store/models/hello-model --run

# 2. Register into the catalog event log:
uv run multiverse model register --slug hello-model

# 3a. On a Docker workstation:
uv run multiverse model build --slug hello-model

# 3b. On an Apptainer / HPC host:
uv run multiverse model build-sif --slug hello-model
```

Open the GUI (**Configure** view) to verify your model appears in the omics compatibility matrix and renders typed hyperparameter and tuning controls.

## Citation Note

When wrapping a published biological method, cite both the original method paper and Multiverse, and archive `model.yaml`, `hyperparameters.schema.json`, `run_manifest.yaml`, and verified bundle digests in Supplementary Material.
