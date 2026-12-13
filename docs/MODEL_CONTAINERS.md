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

The model reads and writes the same container paths on all three targets. An offline compute node uses the SIF prepared on the submitting host.

---

## Single OCI Source & Dual-Digest Provenance (`ADR 0002`)

A strict run anchors model identity to a pinned OCI manifest digest. Apptainer also records the SHA-256 of the SIF it executed. A definition-file build records the SIF checksum and runs with degraded provenance.

```mermaid
flowchart TD
    accTitle: How Docker and Apptainer record image provenance
    accDescr: A pinned OCI digest identifies the source image for both runtimes. Apptainer records the executed SIF checksum and links it to that source. A definition-file SIF records only its own checksum.

    OCI["Pinned OCI manifest digest"] --> D["Docker pulls by digest"]
    OCI --> A["Apptainer materializes a SIF"]
    A --> LINK["SIF checksum + built_from OCI digest"]
    DEF["Build SIF from Singularity.def"] --> LOCAL["SIF checksum only"]
```

| Apptainer image | What the bundle records | How to run |
|---|---|---|
| SIF pulled from a pinned OCI digest | `image_identity` names the OCI source. `runtime_image_identity` records the SIF checksum and a `built_from` digest that must match the source (runtime Grade 4). | `uv run multiverse model build-sif --slug pca --from-digest "$PCA_OCI_REF"`, with `PCA_OCI_REF` set to your pinned registry reference. Strict execution also checks job provenance and host network isolation. |
| SIF built from a definition file | The runtime records the SIF checksum (Grade 3). | `make build-sif slug=pca SIF_METHOD=def-file`, then launch with `--accept-degraded`. |

Use `multiverse verify` on a promoted bundle to check these identities and its artifact checksums. Compare the result digests separately when testing whether two runs produced matching outputs.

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
