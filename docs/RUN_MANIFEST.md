# Run Manifest Reference

The **run manifest** (`run_manifest.yaml`) is the declarative recipe for a Multiverse benchmark. Generated visually from the GUI **Configure** view or authored in YAML (`uv run multiverse manifest template --task embedding`), it is the single human-readable specification needed to reproduce an experiment across **Docker**, **local Apptainer**, or **Slurm + Apptainer**.

---

## Manifest v2 (`schema_version: 2`)

As of `0.3.0`, Multiverse unifies workstation, HPC, sweep, and catalog-free `--simple` execution under **Manifest v2** (`multiverse.app.manifest.ManifestV2`), aligned with `SPEC-01` canonical identity:

```yaml
schema_version: 2
experiment: pbmc-multiome-benchmark
global_seed: 42                     # feeds HKDF-SHA256 per-job seed derivation (SPEC-01)
backend: docker                     # optional: docker (default) | apptainer | slurm (via `multiverse hpc`)
skip_completed: false               # optional: resume over completed SPEC-01 job IDs
accept_degraded: false              # optional: allow SIFs/images without OCI registry digests

metrics:                            # optional scIB metric selection
  bio_conservation: [ari, nmi, silhouette_label]
  batch_correction: [silhouette_batch, ilisi, kbet]

jobs:
  # 1. Multi-replicate baseline (enables mean ± SD & permutation tests in `multiverse report`)
  - dataset: pbmc10k
    model: pca
    replicates: 3
    params:
      n_components: 20

  # 2. GPU deep-learning model with canonical decimal string & optional weight asset
  - dataset: pbmc10k
    model: cobolt
    replicates: 3
    gpu: true
    mem_limit: "32g"
    preprocessing:
      n_top_genes: 2000
      log_normalization: true
    params:
      device: cuda:0
      latent_dimensions: 10
      learning_rate: "0.001"        # non-integer numerics MUST be quoted strings (SPEC-01 §2.5)
      num_epochs: 50
    # assets:                       # mounted read-only at /input/assets/<name>
    #   pretrained:
    #     path: /shared/weights/cobolt.pt
    #     digest: "sha256:0123456789abcdef..."

  # 3. Optuna hyperparameter sweep (each trial gets its own SPEC-01 job_id & seed table)
  - dataset: pbmc10k
    model: multivi
    gpu: true
    sweep:
      metric: model_metrics.elbo
      direction: minimize
      n_trials: 20
      space:
        learning_rate: {type: loguniform, low: "0.0001", high: "0.01"}
        latent_dimensions: {type: int, low: 10, high: 40}
```

> **Why must decimal numbers be quoted strings (`"0.001"`)?** Standard YAML parsers eagerly convert unquoted floats into IEEE-754 binary doubles, which can format differently across languages and break cryptographic job-ID agreement. Authoring non-integer numerics as strings (`SPEC-01 §2.5`) keeps job identity 100% exact end-to-end; containers still receive standard numeric values in `/run/job_spec.json`.

---

## Top-Level Fields (`ManifestV2`)

Manifest v2 sets `extra="forbid"` so typos fail fast before any container starts, reporting all validation problems in aggregate with stable error codes.

| Field | Type | Required | Description |
|---|---|---|---|
| `schema_version` | `2` | yes | Selects the canonical v2 schema. |
| `experiment` | string (`^[A-Za-z0-9][A-Za-z0-9_.-]*$`) | yes | Experiment identifier used in bundle paths and MLflow experiment names. |
| `global_seed` | integer (`0` to $2^{53}-1$) | no (`42`) | Master seed feeding `SPEC-01` HKDF-SHA256 seed derivation for every job and replicate. |
| `backend` | `"docker"` \| `"apptainer"` \| `"slurm"` | no (`"docker"`) | Target execution backend. Overridden by CLI `--backend` or the GUI **Runtime** toggle. (`"slurm"` manifests run via `multiverse hpc submit`.) |
| `skip_completed` | boolean | no (`false`) | Skip jobs whose canonical SPEC-01 `job_id` already has a non-hidden `ARTIFACT_SUCCESS` bundle. |
| `accept_degraded` | boolean | no | Opt into running images/SIFs without a verified OCI registry digest (`built_from`). |
| `metrics` | `{bio_conservation: [...], batch_correction: [...]}` | no | Optional `scIB` metric filter. |
| `slurm` | object | no | Default Slurm directives (`partition`, `account`, `qos`, `clusters`, `time_minutes`, `mem_gb`, `cpus_per_task`, `gpus`, `extra_directives`), overridable per job. |
| `jobs` | non-empty list of `Job` | yes | Benchmark job cells (see below). |

---

## `jobs[]` Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `dataset` | catalog slug (`str`) **or** inline object | yes | Dataset slug from `multiverse catalog list`, or `{slug, path, n_obs, batch_key, cell_type_key, content_digest}` for `--simple` mode. |
| `model` | catalog slug (`str`) **or** inline object | yes | Model slug (`pca`, `mofa`, `mofa-cpu`, `multivi`, `mowgli`, `cobolt`, `totalvi`), or `{slug, image, version, image_digest, sif_path, contract_version}`. |
| `name` | string | no | Optional job label (used as output folder name under `--simple`). |
| `params` | object | no (`{}`) | Model hyperparameters validated against `hyperparameters.schema.json`. Integers as JSON numbers; decimals as quoted strings (`"0.001"`). Unspecified fields inherit schema defaults at runtime. |
| `replicates` | integer (`>= 1`) | no (`1`) | Expands into `N` jobs with `replicate_index` $0 \dots N-1$, each receiving distinct HKDF seeds so `multiverse report` can compute `mean ± SD` and permutation p-values. |
| `assets` | `{name: {path, digest}}` | no (`{}`) | Content-addressed pretrained weights/files verified against `sha256:<64-hex>` and mounted read-only at `/input/assets/<name>`. |
| `sweep` | `{metric, direction, n_trials, storage?, space}` | no | Turns the job into an Optuna study; every trial executes as an identified job. |
| `gpu` | boolean | no (`false`) | Opt-in GPU request (Docker `device_requests`, Apptainer `--nv`, Slurm `--gpus`). Never requested implicitly. |
| `mem_limit` | string (e.g. `"32g"`) | no | Broker memory reservation and Docker/cgroup limit (falls back to `model.yaml:resources.memory_limit`). |
| `preprocessing` | object | no | Per-job preprocessing overrides (`n_top_genes`, `normalization_target_sum`, `log_normalization`, `scale`). |
| `validators` | `"basic"` \| `"strict"` \| `"developer"` | no | Output artifact validation tier. |
| `slurm` | object | no | Per-job Slurm resource overrides merged over top-level `slurm:` and `hpc submit` CLI flags. |

---

## Backend-Specific Recipes

=== "Local Apptainer (Single Host, No Docker)"

    ```yaml
    schema_version: 2
    experiment: pbmc-local-apptainer
    global_seed: 42
    backend: apptainer
    accept_degraded: true   # omit when SIF was pulled via --from-digest

    jobs:
      - dataset: pbmc10k
        model: pca
        replicates: 3
        params:
          n_components: 30
    ```

=== "HPC Cluster (Slurm + Apptainer via `multiverse hpc submit`)"

    ```yaml
    schema_version: 2
    experiment: pbmc-hpc-benchmark
    global_seed: 42
    accept_degraded: false  # strict OCI-derived SIFs by default on HPC
    slurm:
      partition: batch
      account: my_lab_project
      clusters: wice        # optional: multi-cluster Slurm site
      time_minutes: 120
      mem_gb: 32
      cpus_per_task: 8

    jobs:
      - dataset: pbmc10k
        model: mofa-cpu
        replicates: 3
        params:
          n_factors: 20

      - dataset: pbmc10k
        model: multivi
        replicates: 3
        gpu: true
        slurm:
          partition: gpu
          gpus: 1
          mem_gb: 64
          time_minutes: 240
        params:
          latent_dimensions: 20
          learning_rate: "0.001"
          max_epochs: 400
    ```

---

## Inspecting Plans & Converting Legacy v1 Manifests

Existing v1 manifests (`globals:` + `jobs[].dataset_slug` / `model_name` / `model_params`, as well as legacy simple-mode manifests) continue to work with `multiverse run` and `multiverse hpc submit`: they are converted to v2 in memory with every conversion note printed cleanly.

To upgrade a v1 manifest on disk and preview its expanded job matrix, derived seeds, and reproducibility claim boundary:

```bash
# Generate a commented starter v2 manifest:
uv run multiverse manifest template --task embedding > run_manifest.v2.yaml

# Convert an existing v1 manifest to v2 on disk:
uv run multiverse manifest convert run_manifest.yaml --output run_manifest.v2.yaml

# Dry-run plan inspection (job IDs, HKDF seeds, noun grades 1-6, claim boundary):
uv run multiverse manifest plan run_manifest.v2.yaml --backend apptainer
```
