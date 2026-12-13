# Data Registration

This how-to explains how to onboard a prepared biological dataset into the Multiverse catalog (`<state_root>/catalog/events.jsonl`) via the Streamlit **Catalog** view or the CLI (`uv run multiverse data register`).

For notebook-side formatting of `AnnData` and `MuData` files, see [Data Preparation](DATA_PREPARATION.md).

---

## What Registration & Fingerprinting Do

Registration writes a `dataset_registered` event to `catalog/events.jsonl`. Fingerprinting records the processed file’s SHA-256 `content_digest` and observation count in a `dataset_fingerprinted` event. This gives the dataset Grade 6 identity for any execution target.

```mermaid
flowchart TD
    accTitle: Register and fingerprint a dataset
    accDescr: Register a dataset manifest. A prepared dataset can be fingerprinted during registration. A raw-file CLI workflow preprocesses the files and then fingerprints the processed output.

    REG["Register dataset.yaml"] -->|processed_path| AUTO["Fingerprint during registration"]
    REG -->|raw_files| PREP["Preprocess to data/processed.h5mu"]
    PREP --> FP["CLI: multiverse catalog fingerprint"]
    AUTO --> CAT["Catalog records digest and observation count"]
    FP --> CAT
```

The GUI fingerprints after preprocessing. The CLI uses `multiverse catalog fingerprint` as a separate step for raw-file datasets.

---

## Two Registration Modes

A `dataset.yaml` manifest declares **exactly one** of `raw_files` or `processed_path`:

1. **Processed Registration (`processed_path` — fastest when you already have a `.h5mu` or `.h5ad`)**:
   ```yaml
   name: "PBMC Multiome (Processed)"
   omics: ["rna", "atac"]
   processed_path: "data/processed.h5mu"
   metadata_keys:
     batch_key: "batch"
     cell_type_key: "cell_type"
   ```
   Ready and SHA-256 fingerprinted in a single step.

2. **Raw Per-Modality Ingestion (`raw_files` — fuses separate modality files into `data/processed.h5mu`)**:
   ```yaml
   name: "Hello PBMC RNA"
   omics: ["rna"]
   raw_files:
     rna: "data/rna.h5ad"
   metadata_keys:
     batch_key: "batch"
     cell_type_key: "cell_type"
   ```
   Follow registration with `uv run multiverse data preprocess --slug hello_pbmc` (or click **Preprocess** in the GUI **Catalog** view).

Expected folder layout:

```text
store/datasets/hello_pbmc/
  dataset.yaml
  data/
    rna.h5ad            # raw input (if using raw_files)
    processed.h5mu      # materialized input mounted at /input/eval/data.h5mu
```

---

## Register Visually in the GUI

1. Start the GUI (`make gui`) and confirm the sidebar **State root** points to your target project state directory.
2. Open **Catalog** and expand **Register a dataset or model**.
3. Choose **dataset** (if you already wrote `dataset.yaml`) or **dataset from fields** (to fill name, slug, omics, file paths, `batch_key`, and `cell_type_key` directly in the browser).
4. Click **Register** (or **Register dataset**).
5. If your dataset used `raw_files`, click **Preprocess** under *Not preprocessed yet*.
6. Confirm the dataset appears in the **Datasets** table with its cell count (`n_obs`) and content fingerprint.

---

## Register & Manage from the CLI

```bash
# Register one dataset under store/datasets/<slug>/dataset.yaml:
uv run multiverse data register --slug hello_pbmc
# or from any path:
uv run multiverse data register --manifest /shared/datasets/hello_pbmc/dataset.yaml

# Update an intentionally modified dataset manifest:
uv run multiverse data register --slug hello_pbmc --update

# Batch-register every store/datasets/*/dataset.yaml:
make register-all-datasets

# Materialize processed.h5mu for raw_files datasets:
uv run multiverse data preprocess --slug hello_pbmc

# Backfill SHA-256 content fingerprints for any unfingerprinted catalog datasets:
uv run multiverse catalog fingerprint
uv run multiverse catalog list
```

---

## Reference: `dataset.yaml` Fields

| Field | Required | Meaning | Example |
|---|---|---|---|
| `name` | Yes | Human-readable dataset display name. | `"PBMC Multiome RNA+ATAC"` |
| `omics` | Yes | Canonical lowercase modalities present in the dataset. | `["rna", "atac"]` |
| `processed_path` | Conditional | Path (relative to `dataset.yaml`) to an already-prepared `.h5mu` / `.h5ad`. Omit `raw_files`. | `"data/processed.h5mu"` |
| `raw_files` | Conditional | Mapping of modality slug to raw `.h5ad` path (relative to `dataset.yaml`). Omit `processed_path`. | `rna: "data/rna.h5ad"` |
| `metadata_keys.batch_key` | Recommended | `.obs` column identifying technical batch / donor (`>= 2` groups for batch-correction metrics). | `"donor_id"` |
| `metadata_keys.cell_type_key` | Optional | `.obs` column identifying biological cell labels (`>= 2` groups for bio-conservation metrics). | `"cell_type"` |

---

## Why Metadata Keys Control `scIB` Eligibility

```mermaid
flowchart TD
    accTitle: Metadata required for scIB metric families
    accDescr: Cell-type labels enable bio-conservation metrics when they have at least two groups. Batch correction also requires at least two batch groups.
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    A["Prepared Dataset (.obs)"]:::bio --> B{"cell_type_key present<br/>& >= 2 groups?"}:::gate
    A --> C{"batch_key AND cell_type_key<br/>both >= 2 groups?"}:::gate

    B -->|Yes| D["Bio-Conservation Metrics<br/>(ARI, NMI, ASW label, cLISI)"]:::truth
    B -->|No| NA1["Reported as N/A with reason"]:::bio

    C -->|Yes| E["Batch-Correction Metrics<br/>(ASW batch, iLISI, kBET, graph)"]:::truth
    C -->|No| NA2["Reported as N/A with reason"]:::bio
```

---

## Common Errors

| Symptom | Likely Cause | What to Do |
|---|---|---|
| Dataset missing in GUI after CLI registration | CLI and GUI pointed at different state roots. | Check `MULTIVERSE_STATE_DIR` and the GUI sidebar's **State root**. |
| Registration fails with missing file | Relative path in `raw_files` or `processed_path` is wrong. | Make paths relative to the directory containing `dataset.yaml`. |
| Pre-0.3.0 registered datasets missing | Legacy SQLite registries (`asset_registry.db`) are no longer read directly. | Run `uv run multiverse migrate` once to import them into `catalog/events.jsonl`. |
| Batch or bio metrics show `N/A` | `.obs` column missing or has fewer than 2 distinct values. | Check `adata.obs[key].value_counts()` in Jupyter and re-register with `--update`. |
