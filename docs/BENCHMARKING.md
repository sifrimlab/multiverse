# Benchmarking

This guide explains how to design, execute, evaluate, and statistically report multimodal single-cell integration benchmarks in Multiverse—across **Docker workstations** and **Apptainer / Slurm HPC clusters**.

---

## End-to-End Scientific Data & Metric Lifecycle

Every stage preserves exact `.obs` cell alignment, tracks content SHA-256 digests, and guards against common benchmarking pitfalls (such as single-seed comparisons or fabricated dummy labels):

```mermaid
flowchart LR
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    S1["1. Ingest & Fingerprint<br/>dataset.yaml + .h5mu<br/>SHA-256 content_digest + n_obs<br/>batch_key & cell_type_key"]:::bio
    S2["2. Expand Plan<br/>Dataset × Model × Params<br/>× Replicates (0..N-1)<br/>or Optuna Sweep Trials"]:::control
    S3["3. Container Embed<br/>Docker or Apptainer SIF<br/>Produces embeddings.h5<br/>'/latent' (n_obs × d)"]:::truth
    S4{"4. MetricPlan & scIB<br/>Containerized Evaluator<br/>(Docker or evaluation.def SIF)<br/>Honest N/A if key has < 2 groups"}:::gate
    S5["5. Statistical Report<br/>multiverse report<br/>mean ± SD · Holm Perm Tests<br/>CSV · LaTeX · Back to Jupyter"]:::bio

    S1 --> S2 --> S3 --> S4 --> S5
```

---

## Step-by-Step Benchmark Workflow

### Through the Streamlit GUI (`make gui`)

1. **Choose Runtime (Sidebar)**: Select **Docker** (workstation) or **Apptainer** (workstation or HPC node), and click **Start <runtime> daemon** (or prepare to submit to **Slurm**).
2. **Catalog**: Register your `dataset.yaml` (or register from fields), preprocess raw `.h5ad` datasets if needed, and verify that required Docker images or Apptainer `.sif` containers are built.
3. **Configure**:
   - Select compatible `dataset × model` cells from the omics matrix.
   - Set **Replicates** (e.g. `3` or `5` seeds) for statistical comparisons, adjust hyperparameters, or tick **tune** to configure an Optuna hyperparameter sweep.
   - Set an experiment name and `global_seed`, click **Generate manifest**, and click **Proceed to Run**.
4. **Run**: Inspect the dry-run plan (SPEC-01 job IDs, seeds, noun grades) and broker RAM/GPU admission waves, then **Submit to daemon**—or in Apptainer mode, select **Run on → Slurm** to freeze and dispatch jobs across the cluster.
5. **Results**: Follow live progress, inspect automated failure triage or logs (`run.log`, `container.log`, `orchestrator.log`), verify bundle checksums, and optionally click **Sync to MLflow**.
6. **Report & Analysis**: Once jobs reach `ARTIFACT_SUCCESS` (after **Collect** for Slurm workdirs), open **Report → Evaluate the latest launch** to run containerized `scIB` scoring, view `scIB` plots, and export **CSV** or **LaTeX** comparison tables. Open **Analysis** to explore MLflow runs and Optuna parameter-importance charts.

### Headless CLI Equivalent

```bash
# 1. Execute benchmark (Docker, local Apptainer, or HPC Slurm):
uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output
# (or on Slurm: `uv run multiverse hpc submit ...` followed by `uv run multiverse hpc collect ...`)

# 2. Run containerized scIB cohort evaluation (auto-selects Docker -> Apptainer SIF -> host):
uv run multiverse eval --backend auto --output store/artifacts/run_output

# 3. Print statistical comparison & Holm-corrected permutation tests, exporting CSV + LaTeX:
uv run multiverse report --output store/artifacts/run_output --csv scores.csv --latex scores.tex
```

---

## Choosing a Defensible Benchmark Design

### 1. Multi-Replicate Model Comparison (`replicates: N`)

Deep generative models (`MultiVI`, `TotalVI`, `Cobolt`) and stochastic factor initializations vary across random seeds. Setting `replicates: 3` (or `5`) on each job in `run_manifest.yaml` derives independent HKDF seed tables per replicate (`SPEC-01`) so `multiverse report` can:

- Report **`mean ± SD`** across replicates for every metric.
- Stamp single-seed runs explicitly with **`"n=1: no uncertainty estimate"`** so single draws are never mistaken for stable rankings.
- Run **exact unpaired permutation tests** between model pairs with **Holm family-wise error correction**, explicitly separating supported differences from stochastic noise.

### 2. Cross-Dataset Robustness (One Model Family, Many Datasets)

Register each cohort, tissue, or chemistry as its own dataset slug with its own `dataset.yaml` and `content_digest`. `multiverse report` automatically groups tables by dataset digest so scores computed on different underlying cell matrices are never conflated in one table.

### 3. Hyperparameter Sweeps (Optuna)

Add a `sweep:` block in Manifest v2 (or tick **tune** in GUI **Configure**). `SweepService` drives an Optuna study where **every trial is an ordinary identified `PlannedJob`** with its own SPEC-01 `job_id`, HKDF seed table, and immutable bundle—both locally through the daemon and across a Slurm cluster via `multiverse hpc submit`.

---

## Containerized `scIB` Evaluation (`multiverse eval`)

Model runs produce latent embeddings (`embeddings.h5`); **evaluation** scores all ready cohort members per dataset in a single grouped `scIB` pass without ever mutating promoted artifact bundles.

- **Works identically with or without Docker**:
  - `--backend docker` runs `multiverse-evaluate` (`docker-env/evaluation.Dockerfile`).
  - `--backend apptainer` runs `multiverse-evaluate.sif`, built automatically on first use from `docker-env/evaluation.def` (containing the full Python `scib-metrics` stack plus conda-forge R and `kBET`) into `$MULTIVERSE_SIF_DIR` or `<state_root>/sif`.
  - `--backend auto` (default) tries Docker, then Apptainer, then `--backend host` (`multiverse[eval]`).
- **Idempotent re-scoring**: Members already scored (`done`) for the same bundle path are preserved on re-runs unless `--force` (or *Re-evaluate completed members* in the GUI) is specified.

### Honest Metric Gating (`MetricPlan`)

`multiverse/evaluation/metric_plan.py` inspects `.obs` before invoking `scIB`:

- **Bio-conservation metrics** require a valid `cell_type_key` present in `.obs` with **$\ge 2$ distinct groups**.
- **Batch-correction metrics** require both a valid `batch_key` ($\ge 2$ distinct groups) **and** a valid `cell_type_key` ($\ge 2$ distinct groups, since per-label batch metrics such as `kBET` and graph connectivity condition on cell labels).
- Whenever a required key is missing or has only 1 unique value, that metric family is skipped and reported as **`N/A`** with the exact reason—Multiverse never fabricates random placeholder labels.

### Readiness vs. Evaluation Statuses

| Stage | Statuses | Meaning |
|---|---|---|
| **Pre-Evaluation Readiness** (`cohort.json`) | `ready`, `running`, `training_failed`, `cancelled`, `not_submitted`, `missing_artifact_dir`, `bad_artifact_manifest`, `no_embeddings`, `missing_dataset`, `unsupported_dataset` | Determines whether a cohort member has a verified bundle and readable dataset ready for the evaluator. |
| **Post-Evaluation Outcome** (`evaluations/<member_id>.json` & `evaluation_report.json`) | `done`, `pending`, `running`, `obs_mismatch`, `no_embeddings`, `missing_dataset`, `evaluation_failed` (plus projected readiness failures) | Per-member outcome; a failure in one model never aborts scoring the rest of the cohort. |

---

## Reference: Benchmark & Launch Artifacts

### Per-Attempt Immutable Bundle

```text
<output-dir>/store/artifacts/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>/
  artifact_manifest.json      # run IDs, digests, noun grades, runtime isolation & hardware facts
  artifact_manifest.sha256    # sidecar SHA-256 over artifact_manifest.json
  job_spec.json               # exact host-path-free spec & HKDF seed table read by container
  embeddings.h5               # HDF5 dataset `/latent` of shape (n_obs, n_dim)
  metrics.json                # optional model-reported scalars & training history
  metrics.jsonl               # optional crash-safe per-epoch stream from EpochLogger
  umap.png                    # optional latent UMAP preview
  run.log / container.log / orchestrator.log
```

### Per-Launch Evaluation Directory

```text
<output-dir>/.multiverse/launches/<launch_id>/
  cohort.json                         # full launch membership & metadata keys
  manifest.yaml                       # snapshot of the launched manifest
  eval_config.json                    # ready-members config mounted into evaluator container
  evaluations/<member_id>.json        # structured per-member outcome & scIB scores
  evaluation_report.json              # aggregated cohort table consumed by GUI & `multiverse report`
  plots/dataset_<slug>/scib_results.svg
```
