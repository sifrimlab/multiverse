# Multiverse Documentation

**Reproducible benchmarking for multimodal single-cell integration — from workstation Docker to Docker-free Apptainer and Slurm HPC clusters.**

Multiverse sits between two Jupyter notebook sessions: the one where you curate biological datasets (`AnnData` / `MuData`) and the one where you interpret integrated cell embeddings. In between, it replaces fragile shell scripts and conflicting conda environments with an append-only asset catalog, a container-isolated runner supporting **both Docker and Apptainer**, a cluster-ready **Slurm** submission pipeline, containerized `scIB` evaluation, and a unified **Streamlit GUI** + **CLI**.

---

## How Biology and MLOps Meet in Multiverse

```mermaid
flowchart LR
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    subgraph BIO["Bioinformatician's View"]
        direction TB
        B1["Curated AnnData / MuData<br/>+ batch & cell_type keys"]:::bio
        B2["Benchmark Recipe<br/>Models × Params × Replicates"]:::bio
        B3["embeddings.h5 + scIB Report<br/>+ LaTeX Tables & UMAPs"]:::bio
    end

    subgraph ENG["MLOps & HPC Platform Under the Hood"]
        direction TB
        E1[("Hash-Chained Catalog<br/>catalog/events.jsonl + SHA-256")]:::truth
        E2["Application Layer & Kernel<br/>SPEC-01 IDs · HKDF Seeds · Broker"]:::control
        E3["Docker Daemon<br/>(Workstation)"]:::docker
        E4["Apptainer SIF<br/>(Local or Frozen Slurm)"]:::hpc
        E5[("Verified Bundle + Dual Digest<br/>+ Containerized Evaluator")]:::truth
    end

    B1 -->|data register| E1
    E1 --> B2
    B2 -->|manifest v2| E2
    E2 --> E3
    E2 --> E4
    E3 --> E5
    E4 --> E5
    E5 -->|eval & report| B3
```

---

## Two Audiences, One Platform

This documentation is structured around two perspectives. You do not need to know the other side's jargon to get productive quickly.

### For Bioinformaticians & Computational Biologists

You work in `AnnData`, `MuData`, Scanpy, Seurat, Muon, and Jupyter. You want to test which integration model preserves biological cell states while removing donor or chemistry batch effects—whether on a lab workstation or your institute's Slurm cluster—without debugging CUDA conflicts or container flags.

1. Start with **[Getting Started](GETTING_STARTED.md)** for a complete first benchmark from notebook export to UMAP.
2. Read **[Data Preparation](DATA_PREPARATION.md)** and **[Data Registration](DATA_REGISTRATION.md)** for `AnnData` / `MuData` recipes and metadata keys.
3. Read **[Benchmarking](BENCHMARKING.md)** and **[GUI Reference](GUI.md)** to configure replicates, Optuna sweeps, `scIB` evaluations, and statistical comparison reports.
4. Consult **[Models Glossary](reference/MODELS_GLOSSARY.md)** and **[Evaluation Metrics](reference/EVALUATION_METRICS.md)** when choosing models and interpreting scores.

### For MLOps, Research Software & HPC Engineers

You deploy, maintain, or extend the platform on workstations or multi-tenant HPC clusters. You do not need a single-cell biology background: from a systems standpoint, each model container is a stateless function mapping a read-only HDF5 feature tensor (`/input/eval/data.h5mu`) and canonical JSON job spec (`/run/job_spec.json`) to an output embedding matrix (`/output/embeddings.h5`).

1. Start with **[Architecture](ARCHITECTURE.md)** for the layered `multiverse.app` design, append-only state model (`catalog/events.jsonl` + `kernel/journal/`), `LocalApptainerEngine`, and frozen-job HPC seam.
2. Read **[Runner & Orchestration](RUNNER.md)** for Docker vs. Apptainer execution, Slurm `hpc submit` / `hpc collect`, image provenance grades, and maintenance commands (`doctor`, `maintain rebuild-index`, `maintain gc`).
3. Read **[Model Container Contract](MODEL_CONTAINER_CONTRACT.md)**, **[Model Containers](MODEL_CONTAINERS.md)**, **[Model Registration](MODEL_REGISTRATION.md)**, and **[Adding a Model](ADDING_A_MODEL.md)** to package new methods or wrap researcher scripts (`multiverse model wrap`, `multiverse dev`).
4. Read **[Observability](OBSERVABILITY.md)** and **[Developer Guide](DEVELOPER_GUIDE.md)** for MLflow/Optuna service deployment (Docker, Apptainer SIFs, or host processes) and CI invariants.

### Cross-Disciplinary Quick Translator

| Biological Term | MLOps / Systems Equivalent in Multiverse |
|---|---|
| `AnnData` (`.h5ad`) / `MuData` (`.h5mu`) | Structured HDF5 feature matrices (`rna`, `atac`, `adt`) with per-observation metadata table (`.obs`). |
| `.obs[batch_key]` & `.obs[cell_type_key]` | Technical nuisance covariate (to mix) and ground-truth class label (to conserve); never mounted into model containers under Contract v2, used only by the evaluation container. |
| Integration Model (`MultiVI`, `MOFA`, `Cobolt`, ...) | Stateless OCI / SIF container reading `/input/eval/data.h5mu` + `/run/job_spec.json` and writing `/output/embeddings.h5` (`latent` shape `n_obs × d`). |
| `scIB` Benchmark | Containerized post-hoc evaluator (`multiverse-evaluate` Docker image or Apptainer SIF) scoring all cohort embeddings per dataset without mutating promoted bundles. |
| Methods Section / Supplementary File | `run_manifest.yaml` (v2) + deterministic bundle export (`multiverse bundle export`) + `multiverse verify` audit + `multiverse report --latex`. |

---

## Quick Start

**Prerequisites:** Python 3.11+ and [`uv`](https://docs.astral.sh/uv/), plus **either** Docker (workstation) **or** Apptainer/Singularity (Linux server or Slurm HPC cluster).

### Workstation (Docker)

```bash
make bootstrap-docker   # install deps + Docker SDK, initialize state root, register built-in models
make build-pca          # build a baseline model image (or `make build-all`)
make services-up        # optional: start MLflow (:25000) and Optuna Dashboard (:28080)
make setup-docker       # optional: install GUI and evaluation extras
make gui                # launch Streamlit GUI on http://localhost:28501
```

### HPC Cluster or Docker-Free Host (Apptainer + Optional Slurm)

```bash
make bootstrap-apptainer
make setup              # optional: install GUI and host-fallback evaluation extras
make build-sif slug=pca # build SIF from Singularity.def (or use `multiverse model build-sif --from-digest ...`)

# Run locally under Apptainer:
uv run multiverse run --backend apptainer --accept-degraded \
  --manifest run_manifest.yaml --output store/artifacts/run_output

# Or freeze and submit across a Slurm cluster:
uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run \
  --scheduler slurm --partition batch --account <project> --accept-degraded
uv run multiverse hpc collect --workdir /scratch/mvr-run
```

---

## Documentation Map (Diátaxis)

| Type | Page | Primary Audience | Summary |
|---|---|---|---|
| **Tutorial** | [Getting Started](GETTING_STARTED.md) | Bio | First end-to-end benchmark on Docker or Apptainer/Slurm. |
| **How-To** | [Data Preparation](DATA_PREPARATION.md) | Bio | Preparing `AnnData` / `MuData`, raw vs. normalized states, and metadata keys. |
| **How-To** | [Data Registration](DATA_REGISTRATION.md) | Bio | Onboarding datasets into `catalog/events.jsonl` and SHA-256 fingerprinting. |
| **How-To** | [Benchmarking](BENCHMARKING.md) | Bio | Designing comparisons, replicates, sweeps, `scIB` scoring, and statistical reports. |
| **How-To** | [Adding a Model](ADDING_A_MODEL.md) | Bio / Ops | `multiverse model wrap`, `multiverse dev`, and authoring Contract v2 containers. |
| **Reference** | [GUI Reference](GUI.md) | Bio / Ops | Runtime toggle (`Docker \| Apptainer`), views, SIF builder, and Slurm monitor. |
| **Reference** | [Run Manifest](RUN_MANIFEST.md) | Bio / Ops | Manifest v2 (`schema_version: 2`), legacy v1 auto-conversion, sweeps, and `slurm:` blocks. |
| **Reference** | [Runner & Orchestration](RUNNER.md) | Ops / Bio | Docker, local Apptainer, frozen Slurm jobs, daemon CLI, and maintenance commands. |
| **Reference** | [Model Container Contract](MODEL_CONTAINER_CONTRACT.md) | Ops | Contract v2 filesystem paths, `job_spec.json` HKDF seeds, and `multiverse.worker` SDK. |
| **Reference** | [Model Containers](MODEL_CONTAINERS.md) | Ops / Bio | Dual-runtime container concepts, OCI-to-SIF provenance, and built-in model images. |
| **Reference** | [Model Registration](MODEL_REGISTRATION.md) | Ops | `model.yaml` schema, `apptainer` block, JSON hyperparameter schemas, and SIF builds. |
| **Reference** | [Models Glossary](reference/MODELS_GLOSSARY.md) | Bio | Scientific assumptions and hyperparameters of the 7 built-in model packages. |
| **Reference** | [Evaluation Metrics](reference/EVALUATION_METRICS.md) | Bio | `scIB` bio-conservation & batch-correction families and `MetricPlan` eligibility rules. |
| **Explanation** | [Architecture](ARCHITECTURE.md) | Ops | Layered architecture, append-only state truths, `LocalApptainerEngine`, and frozen HPC seam. |
| **Explanation** | [Observability](OBSERVABILITY.md) | Ops | MLflow & Optuna across Docker Compose, Apptainer SIFs, host processes, and SQLite sync. |
| **Explanation** | [Developer Guide](DEVELOPER_GUIDE.md) | Ops | Codebase boundaries, CI gates, and test harnesses. |
| **Process** | [Contributing](CONTRIBUTING.md) | All | Contribution checklists for models, metrics, and docs. |

## License

Distributed under the MIT License. See `LICENSE` for details.
