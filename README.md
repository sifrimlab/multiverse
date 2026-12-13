<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT Liscence][license-shield]][license-url]

<!-- PROJECT LOGO -->
<p align="center">
  <img src="logo_multiverse.png" alt="Logo" width="400">
</p>

**Reproducible benchmarking for multimodal single-cell integration — across Docker workstations and Docker-free Apptainer / Slurm HPC clusters — without making bioinformaticians become infrastructure engineers.**

Multiverse is an open-source MLOps platform for biological multimodal integration studies. You bring the scientific objects you already curate in notebooks (`AnnData`, `MuData`, batch covariates, cell-type annotations, and biological questions). Multiverse handles registration, content fingerprinting, container-isolated execution (**Docker** or **Apptainer**), cluster job scheduling (**Slurm**), Optuna hyperparameter sweeps, `scIB` cohort evaluation, MLflow tracking, statistical comparison tables, and reviewer-verifiable provenance bundles.

The goal is simple: **run a defensible benchmark on your laptop or your university cluster, and prove every step in your paper.**

---

## System Overview: The Bridge Between Two Notebooks

```mermaid
flowchart LR
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e

    subgraph NB1["1. Curate in Jupyter / R"]
        direction TB
        A["AnnData (.h5ad) / MuData (.h5mu)<br/>rna · atac · adt"]:::bio
        B["dataset.yaml<br/>batch_key & cell_type_key"]:::bio
    end

    subgraph MVR["2. Multiverse Control Plane (CLI & Streamlit GUI)"]
        direction TB
        CAT[("Hash-Chained Catalog<br/>catalog/events.jsonl")]:::truth
        PLAN["Manifest v2 & PlanService<br/>SPEC-01 Job IDs + HKDF Seeds"]:::control

        subgraph RUNTIMES["Zero-Path Container Execution (Contract v2)"]
            direction TB
            RT_D["Workstation Docker<br/>RealDockerEngine"]:::docker
            RT_A["Local Apptainer (No Docker)<br/>LocalApptainerEngine + SIF"]:::hpc
            RT_S["HPC Slurm + Apptainer<br/>Frozen Job -> sbatch -> run-local"]:::hpc
        end

        PROM{"Promotion Saga &<br/>Dual-Digest Check"}:::gate
        BUN[("Immutable Bundle<br/>embeddings.h5 + manifest.sha256")]:::truth
        EVAL["Containerized scIB Evaluator<br/>(Docker Image or Apptainer SIF)"]:::gate
    end

    subgraph NB2["3. Interpret & Publish"]
        direction TB
        JUP["Back to Scanpy / Muon<br/>adata.obsm['X_multiverse_*']"]:::bio
        REP["Statistical Report<br/>mean ± SD · Permutation Tests · LaTeX"]:::bio
        VER["Reviewer Verification<br/>Bundle Checksums & Claim Boundary"]:::truth
    end

    A --> CAT
    B --> CAT
    CAT --> PLAN
    PLAN --> RT_D
    PLAN --> RT_A
    PLAN --> RT_S
    RT_D --> PROM
    RT_A --> PROM
    RT_S --> PROM
    PROM --> BUN
    BUN --> EVAL
    BUN --> JUP
    EVAL --> REP
    BUN --> VER
```

---

## Built for Two Communities

| If you are a... | What Multiverse gives you |
|---|---|
| **Bioinformatician / Computational Biologist** | Keep doing exploratory biology in Scanpy, Seurat, Muon, and Jupyter. Compare PCA, MOFA, MultiVI, TotalVI, Mowgli, Cobolt, or your own wrapped Python script (`multiverse model wrap`) through a guided GUI or a single YAML recipe—on a workstation or a shared Slurm cluster—and receive cell-aligned `embeddings.h5` matrices, `scIB` bio-conservation & batch-correction scores, and publication-ready LaTeX `booktabs` tables. |
| **MLOps / HPC Platform Engineer** | A clean, layered Python control plane (`multiverse.app`) over an event-sourced kernel (`mvd`): hash-chained catalog (`catalog/events.jsonl`), append-only run journal, rebuildable SQLite query index, single OCI digest source of truth (`ADR 0002`), daemonless `LocalApptainerEngine` with live isolation probing and crash-surviving wrappers, air-gap-safe **frozen Slurm jobs** guaranteeing local-vs-cluster payload equivalence, and containerized evaluation/observability across both Docker and Apptainer. |

### Division of Responsibilities

| You focus on | Multiverse automates |
|---|---|
| Biological question and dataset preprocessing | Dataset registration, SHA-256 content fingerprinting, and omics compatibility |
| Batch covariates and cell-type annotations | Pre-flight label checks and honest `MetricPlan` gating (`N/A` reasons, never fake labels) |
| Model choice, replicates, and hyperparameter ranges | Isolated Docker or Apptainer execution, HKDF seed derivation, and Optuna sweeps |
| Comparing embeddings and statistical stability | Containerized `scIB` scoring, Holm-corrected permutation tests, MLflow & Optuna UIs |
| Writing a defensible Methods section | Immutable bundles, dual-digest SIF provenance, `multiverse report`, and `multiverse verify` |

---

## How the Workflow Feels

1. **Curate in Jupyter**: Prepare your `AnnData` or `MuData` object and save it under `store/datasets/<slug>/` with a short `dataset.yaml`.
2. **Select your Runtime**: In the Streamlit GUI sidebar (or CLI `--backend`), choose **Docker** (workstation) or **Apptainer** (workstation or HPC cluster).
3. **Register & Fingerprint (`Catalog`)**: Register datasets and models into the append-only catalog; build Docker images or Apptainer `.sif` files with one click or command.
4. **Design the Benchmark (`Configure`)**: Pick compatible `dataset × model` pairs, set replicates, hyperparameters, or Optuna tuning ranges, and generate a `schema_version: 2` `run_manifest.yaml`.
5. **Execute (`Run`)**: Preview broker memory/GPU admission waves and submit to the local **daemon**—or in Apptainer mode, freeze and submit directly to **Slurm** (`multiverse hpc submit`).
6. **Inspect & Verify (`Results`)**: Track live states, inspect failure triage and logs, verify cryptographic bundle checksums, and sync attempts to MLflow.
7. **Evaluate & Compare (`Report` & `Analysis`)**: Run containerized `scIB` evaluation (Docker image or Apptainer SIF), review statistical comparison tables and Optuna trials, and export CSV or LaTeX tables.
8. **Return to Jupyter**: Load `embeddings.h5` (`latent`) straight back into `adata.obsm` for UMAPs, marker discovery, and manuscript figures.

---

## Quick Start

**Prerequisites:** Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

Choose the execution backend that matches your machine:

- **Path A — Workstation with Docker**: Docker Engine + Compose v2.
- **Path B — Docker-Free Linux / Workstation with Apptainer**: `apptainer` (or `singularity`) on `PATH`. No root or Docker daemon needed.
- **Path C — HPC Cluster with Slurm + Apptainer**: `apptainer` (or `singularity`) plus Slurm (`sbatch`, `sacct`, `scancel`) on a shared filesystem.

### Path A: Docker Workstation

```bash
make bootstrap-docker   # install deps + Docker SDK, initialize state root, register models
make build-pca          # build one baseline image (or `make build-all` for every model + evaluator)
make services-up        # optional: MLflow on :25000 and Optuna Dashboard on :28080
make setup-docker       # optional: Streamlit GUI and host-evaluation extras
make gui                # launch Streamlit GUI on http://localhost:28501
```

Headless CLI run:

```bash
uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output
```

### Path B: Local Apptainer (No Docker Daemon)

```bash
make bootstrap-apptainer
make setup              # optional: Streamlit GUI + evaluation extras
# Derive a strict-provenance SIF from a pinned OCI digest (recommended for publications):
uv run multiverse model build-sif --slug pca --from-digest ghcr.io/lab/pca@sha256:<digest>
# Or build locally from the bundled Singularity.def (degraded provenance; opt in at run time):
make build-sif slug=pca
uv run multiverse run --backend apptainer --accept-degraded \
  --manifest run_manifest.yaml --output store/artifacts/run_output
```

### Path C: HPC Cluster (Slurm + Apptainer)

On HPC clusters, jobs are **resolved and frozen once on the login/submitting host** and executed offline inside each Slurm allocation via `multiverse run-local` (validated on VSC wICE; see `RELEASING.md`). Place your state root, SIF directory (`MULTIVERSE_SIF_DIR`), and `--workdir` on storage visible to compute nodes (e.g. `$VSC_DATA` / `$VSC_SCRATCH`):

```bash
make bootstrap-apptainer
make build-sif slug=pca            # or pull by OCI digest with `multiverse model build-sif --from-digest ...`
uv run multiverse doctor --backend slurm

# Submit frozen jobs to Slurm (add --accept-degraded only for .def-built SIFs without an OCI digest):
uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run \
  --scheduler slurm --partition batch --account <project> --accept-degraded

# Reconcile completed allocations with Slurm accounting and populate the launch cohort:
uv run multiverse hpc collect --workdir /scratch/mvr-run

# Score the cohort in the Apptainer evaluation SIF and generate comparison tables:
uv run multiverse eval --backend apptainer --output /scratch/mvr-run
uv run multiverse report --output /scratch/mvr-run --latex benchmark_table.tex
```

> **Observability without Docker:** On Apptainer hosts, the GUI sidebar (**Services**) can build and run MLflow and Optuna Dashboard directly as Apptainer SIFs (`docker-env/mlflow.def`, `docker-env/optuna.def`), or you can run them natively on the host after `make setup-services` via `make mlflow-host` and `make optuna-host`.

See [Getting Started](docs/GETTING_STARTED.md) for a guided tutorial and [Runner & Orchestration](docs/RUNNER.md) for the complete Docker, Apptainer, Daemon, and Slurm operational reference.

---

## The Jupyter Bridge

Multiverse sits cleanly between notebook curation and notebook interpretation.

### 1. Save a `MuData` Object and Manifest from Jupyter

```python
from pathlib import Path
import mudata as md
import yaml

# Assume adata_rna and adata_atac were prepared in Scanpy / Muon
dataset_dir = Path("store/datasets/pbmc_rna_atac")
data_dir = dataset_dir / "data"
data_dir.mkdir(parents=True, exist_ok=True)

mdata = md.MuData({"rna": adata_rna, "atac": adata_atac})
mdata.obs["batch"] = adata_rna.obs["batch"].astype(str)
mdata.obs["cell_type"] = adata_rna.obs["cell_type"].astype(str)
mdata.write_h5mu(data_dir / "processed.h5mu")

manifest = {
    "name": "PBMC RNA+ATAC",
    "omics": ["rna", "atac"],
    "processed_path": "data/processed.h5mu",
    "metadata_keys": {
        "batch": "batch",
        "cell_type": "cell_type",
    },
}
with open(dataset_dir / "dataset.yaml", "w") as f:
    yaml.safe_dump(manifest, f, sort_keys=False)
```

Register and fingerprint it via the GUI **Catalog** view or CLI:

```bash
uv run multiverse data register --slug pbmc_rna_atac
```

### 2. Read a Verified Embedding Back into Jupyter

Every promoted attempt bundle lives at `<output>/store/artifacts/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>/` and contains an HDF5 dataset `latent` aligned to `.obs`:

```python
from pathlib import Path
import h5py
import mudata as md
import scanpy as sc

bundle_dir = Path("store/artifacts/run_output/store/artifacts/<job-folder>/attempt-<id>")

with h5py.File(bundle_dir / "embeddings.h5", "r") as f:
    latent = f["latent"][:]

mdata = md.read_h5mu("store/datasets/pbmc_rna_atac/data/processed.h5mu")
adata = mdata["rna"].copy()
adata.obsm["X_multiverse_pca"] = latent

sc.pp.neighbors(adata, use_rep="X_multiverse_pca")
sc.tl.umap(adata)
sc.pl.umap(adata, color=["batch", "cell_type"])
```

---

## Publishing, Provenance, and Reviewer Verification

Every Multiverse run produces an auditable scientific record:

- **`run_manifest.yaml`** (`schema_version: 2`): exact datasets, models, canonical decimal strings for float hyperparameters, replicate count, `global_seed`, and requested metrics.
- **`job_spec.json`**: host-path-free runtime specification read by the container from `/run/job_spec.json`, including SPEC-01 HKDF-derived per-library RNG seeds (`pythonhashseed`, `python_random`, `numpy`, `torch`, `generic`).
- **`artifact_manifest.json` + `.sha256`**: cryptographic checksums of all outputs, platform git commit, dataset `content_digest`, enforced container isolation flags, hardware fingerprint, and—for Apptainer runs—the **dual-digest pair** (`runtime_image_identity.sif_digest` + `built_from` OCI digest).
- **`.multiverse/launches/<launch_id>/evaluation_report.json`**: launch-scoped `scIB` metrics computed without mutating promoted bundles.
- **Statistical reporting & reviewer CLI**:
  ```bash
  uv run multiverse verify <bundle-dir> --require-strict
  uv run multiverse bundle export <bundle-dir> --output supplementary_bundle.tar.gz
  uv run multiverse report --output store/artifacts/run_output --csv scores.csv --latex scores.tex
  ```

---

## Documentation Map

The documentation in [`docs/`](docs/index.md) follows the [Diátaxis](https://diataxis.fr/) framework and serves both bioinformaticians and MLOps engineers:

| Type | Document | Purpose |
|---|---|---|
| Home | [Documentation Home](docs/index.md) | Dual-audience orientation, concept glossary, and reading paths. |
| Tutorial | [Getting Started](docs/GETTING_STARTED.md) | End-to-end first benchmark on Docker or Apptainer/Slurm. |
| How-To | [Data Preparation](docs/DATA_PREPARATION.md) & [Data Registration](docs/DATA_REGISTRATION.md) | Formatting `AnnData`/`MuData`, metadata keys, and catalog fingerprinting. |
| How-To | [Benchmarking](docs/BENCHMARKING.md) | Replicates, Optuna sweeps, `MetricPlan`-gated `scIB` evaluation, and statistical reports. |
| How-To | [Runner & Orchestration](docs/RUNNER.md) | Docker, local Apptainer, frozen Slurm jobs, daemon workflows, and maintenance. |
| How-To | [Adding a Model](docs/ADDING_A_MODEL.md) | Wrapping scripts (`multiverse model wrap`), dev-kit checks (`multiverse dev`), and container authoring. |
| Reference | [GUI Reference](docs/GUI.md) & [Run Manifest](docs/RUN_MANIFEST.md) | Runtime switch (`Docker \| Apptainer`), views, and Manifest v2/v1 schemas. |
| Reference | [Model Container Contract](docs/MODEL_CONTAINER_CONTRACT.md) & [Model Registration](docs/MODEL_REGISTRATION.md) | Zero-Path Contract v2 (`/run`, `/input/eval`, `/output`), dual-digest SIFs, and `model.yaml`. |
| Reference | [Models Glossary](docs/reference/MODELS_GLOSSARY.md) & [Evaluation Metrics](docs/reference/EVALUATION_METRICS.md) | Built-in model assumptions and `scIB` bio-conservation / batch-correction definitions. |
| Explanation | [Architecture](docs/ARCHITECTURE.md) & [Observability](docs/OBSERVABILITY.md) | Layered `multiverse.app` design, `LocalApptainerEngine`, frozen HPC seam, append-only catalog/journal truths, and MLflow/Optuna projections. |
| Explanation | [Developer Guide](docs/DEVELOPER_GUIDE.md) | Codebase invariants, CI boundary gates, and test suite. |

---

## How to Cite Multiverse

Until a formal preprint or DOI is published, cite the repository release or commit hash used for your study and attach `run_manifest.yaml` plus exported provenance bundles as Supplementary Material:

```text
Multimodal single-cell integration benchmarks were executed with Multiverse (version/commit: <commit>).
The complete benchmark recipe—including dataset digests, container identities, hyperparameters,
replicates, and global seed—is archived as Supplementary File X (`run_manifest.yaml`), with
cryptographically verified per-run bundles validated via `multiverse verify`.
```

## License

Distributed under the MIT License. See `LICENSE` for details.

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/sifrimlab/multiverse.svg?style=for-the-badge
[contributors-url]: https://github.com/sifrimlab/multiverse/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/sifrimlab/multiverse.svg?style=for-the-badge
[forks-url]: https://github.com/sifrimlab/multiverse/network/members
[stars-shield]: https://img.shields.io/github/stars/sifrimlab/multiverse.svg?style=for-the-badge
[stars-url]: https://github.com/sifrimlab/multiverse/stargazers
[issues-shield]: https://img.shields.io/github/issues/sifrimlab/multiverse.svg?style=for-the-badge
[issues-url]: https://github.com/sifrimlab/multiverse/issues
[license-shield]: https://img.shields.io/badge/license-MIT-green?style=for-the-badge
[license-url]: https://github.com/sifrimlab/multiverse/LICENSE
