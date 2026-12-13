# Model Container Contract

This reference defines the normative container I/O boundary (**Contract v2**, `spec/SPEC-02-container-contract.md`) that every model container—whether run under **Docker** or **Apptainer**—must honour. Both the built-in packages under `store/models/` and custom or wrapped third-party models conform to this specification.

> **Fast local verification:** Run `uv run multiverse dev store/models/<slug> --run` to lint your `model.yaml`, JSON schema, and Contract v2 compliance and execute your entrypoint against a synthetic fixture dataset without starting a daemon.

---

## Filesystem Boundary (`contract_version: 2.0.0`)

Declare `contract_version: 2.0.0` and `contract_status: v2-provisional` in `model.yaml`. Both `RealDockerEngine` and `LocalApptainerEngine` derive their bind mounts and environment from `multiverse.contract.layout.model_run_layout`:

| Container Path | Mode | Presence | Description |
|---|---|---|---|
| `/run/job_spec.json` | `ro` | Always | Resolved runtime instruction (hyperparameters, `replicate_index`, SPEC-01 HKDF seed table, asset digests). Machine-written input; never inside `/output`. |
| `/input/eval/data.h5mu` | `ro` | Always | Prepared `MuData` input dataset (single-modality datasets are also packaged as `MuData`). Held-out evaluation references are **never** mounted into model containers. |
| `/input/assets/<name>` | `ro` | When declared | Content-addressed pretrained weights, tokenizers, or auxiliary blobs declared in `jobs[].assets` (`sha256` verified before launch). |
| `/output/embeddings.h5` | `rw` | Required output | HDF5 file containing a 2D float dataset at `/latent` of shape `(n_obs, n_dim)` in exact input `.obs` row order. |
| `/output/telemetry.json` | `rw` | Optional | Self-reported training diagnostics (never treated as a cross-model comparable score). |
| `/output/metrics.json` | `rw` | Optional (2.x) | Accepted in Contract 2.x for scalar `model_metrics` and per-epoch `history` summaries. |
| `/output/umap.png` | `rw` | Optional (2.x) | Quick UMAP visualization preview of the learned latent space. |
| `/output/run.log` | `rw` | Recommended | Structured model log written by `multiverse.worker.setup_container_logging`. |
| `/output/checkpoint/` | `rw` | Always mounted | Working checkpoint directory bound from the attempt's host `run_dir` (excluded from promoted bundles). Must be written atomically (`multiverse.worker.save_checkpoint`); seeded automatically into `--failed-only` partial re-runs. |

Model code **must not** touch any unlisted path, and **must not** write `container.log` or `orchestrator.log` (captured by the host executor).

### Contract v1 Compatibility (`v1-compat`)

Legacy images declaring `contract_version: 1.0.0` continue to run with the v1 layout (`/input/data.h5mu` read-only, `/output/job_spec.json` inside `/output/`). Such runs execute in **degraded** mode: `--strict` refuses them, and promoted bundles stamp `mv_contract_version: 1` and `runtime_environment.contract.layout = "v1-compat"`.

---

## Container Environment Variables

The executor strips the host environment (`--containall --cleanenv` under Apptainer; isolated container env under Docker) and injects a deterministic Contract v2 environment:

| Variable | Contract v2 Value | Purpose |
|---|---|---|
| `MVR_CONTRACT_VERSION` | `2` | Contract major version selector. |
| `MVR_JOB_SPEC_PATH` | `/run/job_spec.json` | Location of resolved job specification. |
| `MVR_INPUT_DATA_PATH` | `/input/eval/data.h5mu` | Location of input `MuData` file. |
| `MVR_ASSETS_DIR` | `/input/assets` | Root directory of mounted content-addressed assets. |
| `MVR_CHECKPOINT_DIR` | `/output/checkpoint` | Atomic checkpoint directory for preemption/failure recovery. |
| `MVR_OUTPUT_DIR` | `/output` | Writable artifact workspace. |
| `TZ` / `LC_ALL` | `UTC` / `C.UTF-8` | Locale and timezone normalization across workstations and HPC nodes. |
| `PYTHONHASHSEED` | `<uint32 decimal>` | SPEC-01 HKDF-derived hash seed, injected **before** the Python interpreter starts. |
| `MULTIVERSE_LOG_LEVEL` | `INFO` / `DEBUG` | Propagated log verbosity for `multiverse.worker`. |

> **Best practice:** Always read paths via `multiverse.worker` (`INPUT_DATA_PATH`, `JOB_SPEC_PATH`, `ASSETS_DIR`, `OUTPUT_DIR`) or `os.environ["MVR_*"]` rather than hardcoding literal strings. `multiverse dev` warns if hardcoded paths appear in `run.py`.

---

## Resolved `job_spec.json` Schema (`SPEC-01` & `SPEC-02`)

`/run/job_spec.json` is an identity-bearing JSON document **free of host paths, wall-clock timestamps, and hardware specifics** so its digest is identical on every machine:

| Field | Type | Required | Description |
|---|---|---|---|
| `contract_version` | string | yes | Target contract version (e.g. `"2.0.0"`). |
| `job_id` | string (`sha256:...`) | optional | Canonical SPEC-01 backend-independent job identity. |
| `model_name` | string | yes | Model slug (e.g. `"pca"`, `"multivi"`, `"cobolt"`). |
| `model_version` | string | yes | Semantic version from `model.yaml` (e.g. `"1.0.0"`). |
| `hyperparameters` | object | yes | Resolved parameters (with `model.yaml` schema defaults filled in). Float parameters arrive as numbers for convenience while identity uses canonical decimal strings. |
| `replicate_index` | integer (`>= 0`) | yes | 0-based replicate index (`0` when `replicates: 1`). |
| `seeds` | object (`str -> str`) | yes | SPEC-01 §8 HKDF-SHA256 derived seeds serialized as **canonical unsigned decimal strings** (`Erratum E1` — safe above $2^{53}-1$): `pythonhashseed`, `python_random`, `numpy`, `torch`, `generic`. Parse with `multiverse.worker.job_seeds(spec)`. |
| `seed` | integer | optional | Convenience copy of the 32-bit `numpy` seed for simple scripts. |
| `assets` | list of `{name, digest}` | yes | Sorted list of mounted `/input/assets/<name>` blobs (`[]` when none). |
| `dataset_slug` | string | optional | Dataset slug for logging/diagnostics. |
| `batch_key` / `cell_type_key` | string | optional | Metadata column names when configured. |
| `preprocessing` | object | optional | Effective preprocessing overrides merged over model defaults. |

Example `/run/job_spec.json`:

```json
{
  "contract_version": "2.0.0",
  "job_id": "sha256:4a8d9e1c2b3f...",
  "model_name": "cobolt",
  "model_version": "1.0.0",
  "dataset_slug": "pbmc10k",
  "replicate_index": 0,
  "hyperparameters": {
    "device": "cuda:0",
    "latent_dimensions": 10,
    "learning_rate": 0.001,
    "num_epochs": 50
  },
  "seed": 218940312,
  "seeds": {
    "generic": "11940284910293847120",
    "numpy": "218940312",
    "python_random": "16029384756102938471",
    "pythonhashseed": "3049182741",
    "torch": "7129384756102938471"
  },
  "assets": []
}
```

---

## Output Formats

### `/output/embeddings.h5` (Required)

```text
/
└── latent     shape: (n_obs, n_dim), dtype: float32 or float64
```

Row count (`n_obs`) and cell ordering **must** match `/input/eval/data.h5mu` exactly. `PromotionSaga` verifies `embeddings.h5` before promoting any run to `ARTIFACT_SUCCESS`.

### `/output/metrics.json` & `/output/telemetry.json` (Optional)

```json
{
  "model_metrics": {"reconstruction_loss": 0.12, "elbo": -1234.5},
  "history": {
    "epoch": [1, 2, 3],
    "train_loss": [10.0, 5.0, 2.0]
  }
}
```

Write finite JSON scalars only (`multiverse.worker.sanitize_nan_inf` cleans non-finite numbers). Self-reported model metrics are useful for convergence checks and single-model Optuna sweeps, whereas cross-model rankings come from the separated `scIB` evaluation container.

---

## Authoring Containers with `multiverse.worker`

The `multiverse[worker]` extra provides zero-orchestrator-dependency helpers for reading Contract v2 inputs, applying HKDF seeds, managing checkpoints, and writing validated outputs:

```python
import random
import numpy as np
import scanpy as sc
from multiverse.worker import (
    INPUT_DATA_PATH,          # resolves $MVR_INPUT_DATA_PATH (/input/eval/data.h5mu)
    JOB_SPEC_PATH,            # resolves $MVR_JOB_SPEC_PATH (/run/job_spec.json)
    OUTPUT_DIR,               # resolves $MVR_OUTPUT_DIR (/output)
    anndata_concatenate,
    asset_path,               # resolves /input/assets/<name>
    build_model_config,
    job_seeds,                # exact integer parser for SPEC-01 decimal-string seed table
    load_input_mudata,
    load_job_spec,
    resolve_device,
    save_checkpoint,          # atomic temp-file + rename into /output/checkpoint/
    save_embeddings,
    save_umap,
    setup_container_logging,
)


def main() -> None:
    setup_container_logging(OUTPUT_DIR)
    spec = load_job_spec()
    seeds = job_seeds(spec)

    random.seed(seeds["python_random"])
    np.random.seed(seeds["numpy"])

    cfg = build_model_config("pca", spec, OUTPUT_DIR)
    mdata = load_input_mudata()
    adata = anndata_concatenate([mdata[m] for m in mdata.mod], list(mdata.mod))

    n_comps = cfg["model"]["pca"].get("n_components", 50)
    sc.pp.pca(adata, n_comps=n_comps)

    save_embeddings(adata.obsm["X_pca"], OUTPUT_DIR)
    save_umap(adata.obsm["X_pca"], adata.obs, OUTPUT_DIR)


if __name__ == "__main__":
    main()
```

---

## Dual-Runtime Build Patterns (Docker & Apptainer)

Both build recipes run with the **repository root** as context so they can install `multiverse[worker]` alongside the model's `environment.yml`:

=== "Dockerfile (`store/models/<slug>/container/Dockerfile`)"

    ```dockerfile
    FROM mambaorg/micromamba:2.3.0
    USER root
    WORKDIR /app

    COPY store/models/<slug>/container/environment.yml /tmp/environment.yml
    RUN micromamba create -y -f /tmp/environment.yml && micromamba clean -afy
    ENV PATH=/opt/conda/envs/<env-name>/bin:/opt/conda/bin:$PATH
    ENV LD_LIBRARY_PATH=/opt/conda/envs/<env-name>/lib:$LD_LIBRARY_PATH

    COPY pyproject.toml README.md /tmp/multiverse/
    COPY multiverse/ /tmp/multiverse/multiverse/
    RUN pip install --no-cache-dir "/tmp/multiverse[worker]"

    COPY store/models/<slug>/container/run.py /app/run.py
    ENTRYPOINT ["python", "/app/run.py"]
    ```

=== "Apptainer Definition (`store/models/<slug>/container/Singularity.def`)"

    ```singularity
    Bootstrap: docker
    From: mambaorg/micromamba:2.3.0

    %files
        store/models/<slug>/container/environment.yml /tmp/environment.yml
        pyproject.toml /opt/multiverse/pyproject.toml
        README.md /opt/multiverse/README.md
        multiverse /opt/multiverse/multiverse
        store/models/<slug>/container/run.py /app/run.py

    %environment
        export PATH=/opt/conda/envs/<env-name>/bin:/opt/conda/bin:$PATH
        export LD_LIBRARY_PATH=/opt/conda/envs/<env-name>/lib:$LD_LIBRARY_PATH

    %post
        export PATH=/opt/conda/bin:$PATH
        micromamba create -y -f /tmp/environment.yml && micromamba clean -afy
        /opt/conda/envs/<env-name>/bin/pip install --no-cache-dir "/opt/multiverse[worker]"

    %runscript
        exec /opt/conda/envs/<env-name>/bin/python /app/run.py "$@"
    ```

> **Note on `Singularity.def` paths:** Ensure `/opt/conda/bin` is on `PATH` during `%post` and copy `multiverse` directly to `/opt/multiverse/multiverse` (not nested an extra level deep) so `import multiverse.worker` resolves cleanly inside the resulting `.sif`.

---

## Determinism and Failure Modes

| Symptom | Cause | Fix |
|---|---|---|
| `contract_violation`: missing `embeddings.h5` | Entrypoint exited `0` without writing `/output/embeddings.h5`. | Call `save_embeddings(latent, OUTPUT_DIR)` before exiting. |
| `contract_violation`: row count mismatch | Model filtered cells without preserving full `.obs` index alignment. | Produce one row per cell in `/input/eval/data.h5mu` in identical `.obs` order. |
| `multiverse dev` flags hardcoded path | Script opens `"/input/data.h5mu"` or `"/output/job_spec.json"` directly. | Use `multiverse.worker` (`INPUT_DATA_PATH`, `JOB_SPEC_PATH`) or `MVR_*` env vars. |
| Seed parse error in `job_seeds` | Passing floats or ignoring `seeds` decimal strings. | Parse `spec["seeds"]` via `job_seeds(spec)` (exact integer parsing, never float). |
| Non-deterministic outputs across runs | Unseeded RNGs or wall-clock UMAP/PyTorch defaults. | Seed `random`, `numpy`, and `torch.manual_seed(seeds["torch"])` before training; use `resolve_device()`. |
