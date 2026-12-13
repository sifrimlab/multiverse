# Model Containers

Multiverse executes every integration model inside an isolated container—either via **Docker** on workstations or via **Apptainer (Singularity) `.sif` images** on Docker-free servers and Slurm HPC clusters.

This container boundary solves two hard problems simultaneously:

1. **For MLOps & HPC engineers (dependency & GPU isolation)**: Incompatible scientific stacks (`scvi-tools`, `mofapy2`, `mowgli`, `cobolt`, differing PyTorch/CUDA and R/conda libraries) run side-by-side on the same machine without ever polluting the host environment.
2. **For Bioinformaticians (effortless reproducibility)**: You never activate fragile virtual environments by hand, and every result records cryptographic proof of the exact model environment that produced it.

For full technical specifications, see:

- **[Model Container Contract](MODEL_CONTAINER_CONTRACT.md)** — the normative Zero-Path I/O contract (`SPEC-02`, Contract v2) and `multiverse.worker` SDK.
- **[Model Registration](MODEL_REGISTRATION.md)** — `model.yaml`, hyperparameter schemas, and SIF materialization.
- **[Adding a Model](ADDING_A_MODEL.md)** — wrapping a Python script with `multiverse model wrap` or authoring a custom image.

---

## The Zero-Path Container Sandbox (Contract v2)

One pure layout function (`multiverse.contract.layout.model_run_layout`) configures identical read-only inputs, writable outputs, and `MVR_*` environment variables for **both Docker and Apptainer**:

```mermaid
flowchart LR
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e

    subgraph IN["Read-Only Mounts (ro)"]
        direction TB
        JS["/run/job_spec.json<br/>Params · HKDF Seeds · Replicate"]:::truth
        DT["/input/eval/data.h5mu<br/>Prepared Feature Matrices<br/>(No held-out eval reference!)"]:::truth
        AS["/input/assets/{name}<br/>Optional Digest-Verified Weights"]:::truth
    end

    subgraph BOX["Isolated Container (Docker or Apptainer SIF)"]
        direction TB
        ENV["Normalized Environment<br/>MVR_CONTRACT_VERSION=2<br/>TZ=UTC · LC_ALL=C.UTF-8<br/>PYTHONHASHSEED={HKDF}"]:::control
        SDK["Model Code + multiverse.worker<br/>load_input_mudata() · job_seeds()<br/>save_embeddings()"]:::gate
        ENV --> SDK
    end

    subgraph OUT["Writable Mounts (rw)"]
        direction TB
        EMB["/output/embeddings.h5<br/>HDF5 dataset '/latent' (n_obs × d)"]:::truth
        TEL["/output/telemetry.json<br/>/output/metrics.json + umap.png<br/>/output/run.log"]:::truth
        CKP["/output/checkpoint/<br/>Run-dir bound (resume-ready,<br/>excluded from bundle)"]:::control
    end

    JS --> SDK
    DT --> SDK
    AS --> SDK
    SDK --> EMB
    SDK --> TEL
    SDK --> CKP
```

No host filesystem paths ever appear inside model code. The exact same image runs unchanged on a developer laptop, a shared Linux server, and an air-gapped HPC compute node.

---

## Single OCI Source & Dual-Digest Provenance (`ADR 0002`)

How do you prove that an Apptainer `.sif` run on a university Slurm cluster executed the exact same model code as a Docker run on a workstation?

Multiverse anchors strict container identity to a **single OCI manifest digest**, while remaining pragmatic for local exploratory builds:

```mermaid
flowchart TD
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef proj fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,stroke-dasharray: 5 3,color:#111827

    OCI["Pinned OCI Manifest Digest<br/>ghcr.io/lab/model@sha256:8f3c...<br/>(Grade 6: registry_digest)"]:::truth

    OCI -->|Docker pull by digest| D_STRICT["Docker Strict Run<br/>image_identity: registry_digest<br/>(Grade 6 — Strict-Admissible)"]:::docker
    OCI -->|multiverse model build-sif --from-digest| A_STRICT["Apptainer Dual-Digest SIF<br/>Cache: apptainer/sif/{oci-digest}.sif<br/>runtime_image_identity: sif_digest<br/>built_from: sha256:8f3c...<br/>(Grade 4 — Strict-Admissible)"]:::hpc

    DEF["Local Dockerfile or Singularity.def<br/>(Fast local / cluster dev without registry)"]:::proj
    DEF -->|make build-pca / make build-sif| DEG["Exploratory Degraded Run<br/>Docker local tag (Grade 1-2) or<br/>SIF without built_from (Grade 3)<br/>(Requires --accept-degraded on HPC)"]:::proj

    D_STRICT --> VER{"Promotion & Reviewer Audit<br/>multiverse verify"}:::gate
    A_STRICT --> VER
    DEG --> VER
```

- **Publication runs (Grades 4–6)**: Derive SIFs from a pinned OCI digest (`uv run multiverse model build-sif --slug <slug> --from-digest <repo>@sha256:<hex>`). At promotion, Multiverse verifies `runtime_image_identity.built_from == image_identity.value`.
- **Exploratory runs (Grades 1–3)**: Build directly from `Dockerfile` (`make build-<slug>`) or `Singularity.def` (`make build-sif slug=<slug>`). Multiverse never silently hides the missing registry link—it stamps the bundle's grade and claim boundary honestly.

---

## Built-in Model Packages

All seven built-in models live under `store/models/<slug>/`, target **Contract v2** (`contract_version: 2.0.0`), and ship both a `Dockerfile` and an Apptainer `Singularity.def`:

| Slug | Display Name | Docker Image | Modalities | GPU Default (`Singularity.def`) | Summary |
|---|---|---|---|---|---|
| `pca` | `PCA` | `multiverse-pca:1.0.0` | `any` | CPU | Linear principal-component baseline via Scanpy. |
| `mofa` | `MOFA` | `multiverse-mofa:1.0.0` | `any` | CPU / GPU | Multi-Omics Factor Analysis (`MOFA+` via `muon`). |
| `mofa-cpu` | `MOFA-Cpu` | `multiverse-mofa-cpu:1.0.0` | `any` | CPU | Lightweight CPU-only build of `MOFA+` without CUDA libraries. |
| `multivi` | `MultiVI` | `multiverse-multivi:1.0.0` | `rna`, `atac` | GPU (`--nv`) | Deep variational autoencoder for joint RNA + ATAC (`scvi-tools`). |
| `totalvi` | `TotalVI` | `multiverse-totalvi:1.0.0` | `rna`, `adt` | GPU (`--nv`) | Joint RNA + CITE-seq surface protein VAE (`scvi-tools`). |
| `mowgli` | `Mowgli` | `multiverse-mowgli:1.0.0` | `any` | CPU / GPU | Integrative NMF + Optimal Transport factor model. |
| `cobolt` | `Cobolt` | `multiverse-cobolt:1.0.0` | `rna`, `atac` | GPU (`--nv`) | Multimodal hierarchical Bayesian generative model. |

### Building Built-in Containers

=== "Docker Workstation"

    ```bash
    make build-pca        # build a single model image
    make build-evaluate   # build the scIB evaluation image
    make build-all        # build all 7 model images + evaluation image
    ```

=== "Apptainer / HPC (No Docker Required)"

    ```bash
    # Pull from a pinned OCI digest (strict Grade 4 provenance):
    uv run multiverse model build-sif --slug pca --from-digest ghcr.io/lab/multiverse-pca@sha256:<digest>

    # Or build directly from bundled Singularity.def files (degraded Grade 3 provenance):
    make build-sif slug=pca SIF_OUTPUT_DIR=/scratch/sifs
    make build-sifs SIF_OUTPUT_DIR=/scratch/sifs
    ```

*(Every model build installs the lightweight `multiverse[worker]` SDK from the repository root into `/opt/multiverse` or `/tmp/multiverse`, ensuring consistent Contract v2 path handling across both Docker and Apptainer.)*
