# Getting Started

This tutorial walks through your first complete Multiverse benchmark—from saving a curated `AnnData` or `MuData` object in Jupyter, to running integration models in isolated containers (**either via Docker on a workstation or via Apptainer / Slurm on a Docker-free server or HPC cluster**), scoring embeddings with `scIB`, and loading the latent representation back into Scanpy.

---

## Your End-to-End Journey

```mermaid
flowchart TD
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    S0{"Where are you running?"}:::control
    S0 -->|Workstation with Docker| B_DOC["make bootstrap-docker<br/>make build-pca && make setup-docker"]:::docker
    S0 -->|Linux / HPC with Apptainer| B_APP["make bootstrap-apptainer<br/>make build-sif slug=pca && make setup"]:::hpc

    B_DOC --> S1
    B_APP --> S1

    S1["Step 1–2: Save AnnData / MuData<br/>+ dataset.yaml from Jupyter"]:::bio
    S2["Step 3: Register & Fingerprint Dataset<br/>(GUI Catalog or multiverse data register)"]:::control
    S3["Step 4: Build Manifest v2<br/>(GUI Configure: dataset × model × replicates)"]:::control

    S1 --> S2 --> S3

    S3 --> EX{"Execute Benchmark (Step 5)"}:::control
    EX -->|Workstation Daemon / CLI| R_DOC["Docker Container Run"]:::docker
    EX -->|Single-Node Apptainer| R_APP["Local Apptainer SIF Run"]:::hpc
    EX -->|Multi-Node Cluster| R_SLM["Frozen Slurm Submission<br/>(hpc submit -> hpc collect)"]:::hpc

    R_DOC --> BUND
    R_APP --> BUND
    R_SLM --> BUND

    BUND[("Immutable Bundle (ARTIFACT_SUCCESS)<br/>embeddings.h5 + artifact_manifest.json")]:::truth
    S6["Step 6: Containerized scIB Evaluation & Report<br/>(GUI Report or multiverse eval + multiverse report)"]:::control
    S7["Step 7: Load embeddings.h5['latent']<br/>Back into Jupyter / Scanpy"]:::bio

    BUND --> S6 --> S7
```

---

## Before You Start: Initialize Your Environment

You need **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/), plus **either** Docker **or** Apptainer (or Singularity).

### Option A: Workstation with Docker

```bash
make bootstrap-docker       # install deps + Docker SDK, initialize state root, register built-in models
make build-pca              # build the fast PCA baseline image (or `make build-all`)
make build-evaluate         # optional: prebuild the scIB evaluation image
make services-up            # optional: start MLflow (:25000) and Optuna Dashboard (:28080)
make setup-docker           # optional: install Streamlit GUI extras
make gui                    # launch Streamlit on http://localhost:28501
```

### Option B: Docker-Free Server or Slurm HPC Cluster (Apptainer)

On a cluster, run heavy SIF builds and the GUI on an interactive compute node (never fill a small `$HOME` quota—point `MULTIVERSE_SIF_DIR` at project scratch if needed):

```bash
export MULTIVERSE_SIF_DIR=/scratch/<project>/multiverse-sifs   # optional, saves quota
make bootstrap-apptainer    # verify uv + apptainer, initialize state root, register models
make setup                  # optional: install Streamlit GUI extras
make build-sif slug=pca     # build PCA SIF from Singularity.def (no Docker daemon needed)

# Optional sanity check for Apptainer (or Slurm + Apptainer):
uv run multiverse doctor --backend apptainer
# uv run multiverse doctor --backend slurm
```

To access the Streamlit GUI running on a remote cluster node, bind localhost and forward the port over SSH:

```bash
uv run python -m streamlit run multiverse/gui_v2.py --server.address 127.0.0.1 --server.port 28501
# From your laptop:
ssh -J <user>@<login-node> -L 28501:127.0.0.1:28501 <user>@<compute-node>
```

> **MLflow & Optuna without Docker:** From the GUI sidebar (**Services**), you can build and start MLflow and Optuna Dashboard directly as Apptainer SIFs, or run them on the host after `make setup-services` with `make mlflow-host` and `make optuna-host`.

---

## Step 1: Prepare Your Data in Jupyter

For a single-modality RNA baseline, save an `AnnData` `.h5ad` file:

```python
from pathlib import Path
import scanpy as sc

# adata = sc.read_h5ad("my_project/processed_pbmc.h5ad")
adata.obs["batch"] = adata.obs["donor_id"].astype(str)
adata.obs["cell_type"] = adata.obs["manual_annotation"].astype(str)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=3000)

dataset_dir = Path("store/datasets/pbmc_rna")
(dataset_dir / "data").mkdir(parents=True, exist_ok=True)
adata.write_h5ad(dataset_dir / "data" / "rna.h5ad")
```

For multimodal RNA + ATAC data, save a `MuData` `.h5mu` file directly:

```python
from pathlib import Path
import mudata as md

dataset_dir = Path("store/datasets/pbmc_multiome")
(dataset_dir / "data").mkdir(parents=True, exist_ok=True)

mdata = md.MuData({"rna": adata_rna, "atac": adata_atac})
mdata.obs["batch"] = adata_rna.obs["donor_id"].astype(str)
mdata.obs["cell_type"] = adata_rna.obs["cell_type"].astype(str)
mdata.write_h5mu(dataset_dir / "data" / "processed.h5mu")
```

---

## Step 2: Create a `dataset.yaml` Manifest

If you wrote raw per-modality `.h5ad` files (`pbmc_rna` above), declare `raw_files` (Multiverse will fuse them into `processed.h5mu` during preprocessing):

```python
import yaml

manifest = {
    "name": "PBMC RNA",
    "omics": ["rna"],
    "raw_files": {"rna": "data/rna.h5ad"},
    "metadata_keys": {"batch": "batch", "cell_type": "cell_type"},
}
with open("store/datasets/pbmc_rna/dataset.yaml", "w") as f:
    yaml.safe_dump(manifest, f, sort_keys=False)
```

If you already saved `data/processed.h5mu` (`pbmc_multiome` above), declare `processed_path: "data/processed.h5mu"` instead of `raw_files` to skip preprocessing.

- **`batch`** names the technical covariate (donor, lane, chemistry) that batch-correction metrics evaluate.
- **`cell_type`** names the biological annotation used by supervised bio-conservation metrics.
- If either column is absent or has only a single group, models still run normally and `MetricPlan` marks inapplicable metric families as `N/A` with a clear reason—Multiverse never invents biological labels.

---

## Step 3: Register and Fingerprint the Dataset

### In the Streamlit GUI

1. In the left sidebar, set **Runtime** to **Docker** or **Apptainer**.
2. Open the **Catalog** view and expand **Register a dataset or model**.
3. Choose **dataset** and enter `store/datasets/pbmc_rna/dataset.yaml` (or choose **dataset from fields** to let the GUI write the manifest).
4. Click **Register**. If you registered `raw_files`, click **Preprocess** when offered so `processed.h5mu` is materialized and SHA-256 fingerprinted.

### From the CLI

```bash
uv run multiverse data register --slug pbmc_rna
uv run multiverse data preprocess --slug pbmc_rna   # only needed for raw_files datasets
uv run multiverse catalog list
```

---

## Step 4: Configure the Benchmark Recipe

1. Open the **Configure** view in the GUI.
2. Inspect the omics **compatibility matrix**—only compatible `dataset × model` pairs are selectable (modality-agnostic baselines like `PCA`, `MOFA`, and `Mowgli` match any dataset; `MultiVI` and `Cobolt` match `rna + atac`; `TotalVI` matches `rna + adt`).
3. Select your pairs and adjust hyperparameters via schema-generated controls.
   - Set **Replicates** (e.g. `3`) so `multiverse report` can compute `mean ± SD` and statistical permutation tests across derived seeds.
   - Optionally tick **tune** on parameters to configure an **Optuna sweep**.
4. Set an **Experiment** name and **Global seed**, then click **Generate manifest** and **Proceed to Run**.

*(Prefer authoring YAML directly? Run `uv run multiverse manifest template --task embedding` to generate a commented `schema_version: 2` manifest.)*

---

## Step 5: Launch and Monitor

### In the Streamlit GUI

1. In the sidebar, click **Start Docker daemon** or **Start Apptainer daemon** if none is running (for `.def`-built SIFs in Apptainer mode, leave *Accept degraded images* ticked).
2. In the **Run** view, review the dry-run **Plan** (canonical SPEC-01 job IDs, derived seeds, reproducibility grades) and the broker **Admission Preview** (RAM waves and GPU checks).
3. Submit:
   - **On this machine (Docker or local Apptainer)**: Click **Submit to daemon**.
   - **On a Slurm cluster (Apptainer mode)**: Switch **Run on** to **Slurm**, fill in your shared `workdir`, `partition`, and `account`, and submit (`multiverse hpc submit` runs detached).
4. Follow live state transitions (`PENDING → ADMITTED → RUNNING → EVALUATING → PROMOTING → ARTIFACT_SUCCESS`).

### From the CLI

```bash
# Workstation Docker:
uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output

# Single-host Apptainer (with a .def-built SIF):
uv run multiverse run --backend apptainer --accept-degraded \
  --manifest run_manifest.yaml --output store/artifacts/run_output

# HPC Slurm + Apptainer:
uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run \
  --scheduler slurm --partition batch --account <project> --accept-degraded
uv run multiverse hpc collect --workdir /scratch/mvr-run
```

---

## Step 6: Evaluate Embeddings and Generate Reports

Once runs reach `ARTIFACT_SUCCESS`, score all cohort embeddings together using the isolated `scIB` evaluation container (`multiverse-evaluate` Docker image in Docker mode, or `multiverse-evaluate.sif` built automatically from `docker-env/evaluation.def` in Apptainer mode):

1. Open the **Report** view in the GUI (or **Results → Slurm jobs → Collect**, then **Report**) and click **Evaluate the latest launch**.
2. Inspect the `scIB` comparison table, bio-conservation and batch-correction plots, and download **CSV** or **LaTeX** (`booktabs`) tables.

From the CLI:

```bash
uv run multiverse eval --backend auto --output store/artifacts/run_output
uv run multiverse report --output store/artifacts/run_output --csv report.csv --latex report.tex
```

### Understanding Bundle & Evaluation Layouts

Each promoted attempt gets its own immutable directory under deterministic job folders:

```text
<output-dir>/store/artifacts/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>/
  artifact_manifest.json      # digests, noun grades, runtime isolation & hardware facts
  artifact_manifest.sha256    # tamper-evident sidecar checksum
  job_spec.json               # exact host-path-free spec & HKDF seed table
  embeddings.h5               # HDF5 dataset `/latent` of shape (n_obs, n_dim)
  metrics.json                # optional model training diagnostics
  umap.png                    # optional quick UMAP preview
  run.log                     # in-container SDK log (multiverse.worker)
  container.log               # host-captured container stdout/stderr
  orchestrator.log            # host executor transitions & promotion reasoning
```

Launch-scoped evaluation files sit alongside the cohort so promoted bundles are never modified:

```text
<output-dir>/.multiverse/launches/<launch_id>/
  cohort.json
  eval_config.json
  evaluations/<member_id>.json
  evaluation_report.json
  plots/dataset_<dataset_slug>/scib_results.svg
```

---

## Step 7: Bring Embeddings Back to Jupyter

Copy the bundle path from the **Results** view (or CLI output) and attach `/latent` directly to `.obsm`:

```python
from pathlib import Path
import h5py
import scanpy as sc

bundle_dir = Path(
    "store/artifacts/run_output/store/artifacts/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>"
)

with h5py.File(bundle_dir / "embeddings.h5", "r") as f:
    embedding = f["latent"][:]

adata = sc.read_h5ad("store/datasets/pbmc_rna/data/rna.h5ad")
adata.obsm["X_multiverse_pca"] = embedding

sc.pp.neighbors(adata, use_rep="X_multiverse_pca")
sc.tl.umap(adata)
sc.pl.umap(adata, color=["batch", "cell_type"])
```

---

## Common Issues

| Symptom | Likely Cause | What to Do |
|---|---|---|
| Dataset missing in **Configure** | Registered into a different state root, or raw files not preprocessed yet. | Check **State root** in the GUI sidebar; in **Catalog**, click **Preprocess** if listed under *Not preprocessed yet*. |
| Apptainer pre-flight refuses model | No `.sif` built and no pinned OCI digest in catalog. | Run `make build-sif slug=<slug>` or use **Catalog → Build Apptainer SIFs**. |
| Strict refusal on `.def`-built SIF | Definition-file SIFs have no OCI `built_from` digest (Grade 3). | Pass `--accept-degraded` for exploratory runs, or pull from a pinned digest with `multiverse model build-sif --from-digest ...`. |
| Job reaches `FAILED` | Model runtime error, resource OOM, or output contract violation. | Check the automated failure triage panel in **Results** (or `uv run multiverse runs show <attempt>`) and read `orchestrator.log` + `container.log`. |
| Metric family shows `N/A` | `.obs[batch_key]` or `.obs[cell_type_key]` is missing or has < 2 distinct groups. | Verify column names and group counts in Jupyter, then re-register with `--update`. |

---

## Writing Your Methods Section

Before submitting a manuscript, verify and export your bundles:

```bash
uv run multiverse verify <bundle-dir>
uv run multiverse bundle export <bundle-dir> --output supplementary_run.tar.gz
```

Archive `run_manifest.yaml`, `evaluation_report.json`, the LaTeX/CSV output of `multiverse report`, and exported bundle archives with your Supplementary Material.

## Where to Go Next

- [Data Preparation](DATA_PREPARATION.md) — detailed recipes for RNA, RNA+ATAC, and CITE-seq RNA+ADT.
- [Benchmarking](BENCHMARKING.md) — replicates, Optuna sweeps, `scIB` gating, and permutation tests.
- [Runner & Orchestration](RUNNER.md) — deep dive into Docker, local Apptainer, and Slurm clusters.
- [Models Glossary](reference/MODELS_GLOSSARY.md) & [Evaluation Metrics](reference/EVALUATION_METRICS.md) — model assumptions and metric definitions.
