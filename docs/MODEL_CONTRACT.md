# Model Contract (Quick Summary)

> The full normative specification is **[Model Container Contract](MODEL_CONTAINER_CONTRACT.md)** (`spec/SPEC-02-container-contract.md`).

Use this page as a one-minute conceptual cheat sheet: a model container in Multiverse—whether executed under **Docker** or **Apptainer**—is a stateless program that reads read-only inputs located by `MVR_*` environment variables and writes an aligned latent embedding matrix to `/output/embeddings.h5`, with **zero knowledge of the host filesystem**.

```mermaid
flowchart LR
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b

    A["/input/eval/data.h5mu (ro)<br/>$MVR_INPUT_DATA_PATH"]:::truth --> C["Model Container<br/>(Docker or Apptainer SIF)"]:::control
    B["/run/job_spec.json (ro)<br/>$MVR_JOB_SPEC_PATH"]:::truth --> C
    W["/input/assets/{name} (ro)<br/>$MVR_ASSETS_DIR (optional)"]:::truth --> C
    C --> D["/output/embeddings.h5 (rw)<br/>HDF5 dataset '/latent'"]:::truth
    C --> E["/output/metrics.json & run.log (rw)"]:::truth
```

---

## The Zero-Path Promise

Researchers never rewrite model commands when moving a benchmark from a laptop folder to `/scratch` on a Slurm cluster. Multiverse maps host paths into the Contract v2 namespace automatically; container code reads `MVR_*` environment variables (or uses `multiverse.worker`).

---

## Minimal Contract v2 "Hello World" Model

```python
import json
import os
from pathlib import Path
import h5py
import mudata as md
import numpy as np

spec_path = Path(os.environ.get("MVR_JOB_SPEC_PATH", "/run/job_spec.json"))
data_path = Path(os.environ.get("MVR_INPUT_DATA_PATH", "/input/eval/data.h5mu"))
out_dir = Path(os.environ.get("MVR_OUTPUT_DIR", "/output"))

spec = json.loads(spec_path.read_text())
numpy_seed = int(spec["seeds"]["numpy"]) if "seeds" in spec else int(spec.get("seed", 42))

mdata = md.read_h5mu(data_path)
rng = np.random.default_rng(numpy_seed)
latent = rng.normal(size=(mdata.n_obs, 5)).astype("float32")

with h5py.File(out_dir / "embeddings.h5", "w") as f:
    f.create_dataset("latent", data=latent)

(out_dir / "metrics.json").write_text(
    json.dumps({"model_metrics": {"hello_world_score": 1.0}})
)
```

*(Even simpler: if you already have a Python function `embed(input_path, params, seed)`, run `uv run multiverse model wrap --script my_model.py --env requirements.txt --name MyModel --output store/models/my-model` to generate the full Contract v2 container directory automatically! See [Adding a Model](ADDING_A_MODEL.md).)*

## Common Errors

See [Model Container Contract — Determinism and Failure Modes](MODEL_CONTAINER_CONTRACT.md#determinism-and-failure-modes).
