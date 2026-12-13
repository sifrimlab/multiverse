# Data Preparation

This how-to explains how to prepare single-cell and multimodal biological datasets (`AnnData` / `MuData`) in Jupyter or R before registering them in Multiverse.

---

## Biological Data Principles in Multiverse

Multiverse **does not** silently alter your scientific preprocessing choices. Instead, it preserves your prepared matrices, fingerprints their exact bytes with SHA-256, and makes your metadata and preprocessing choices explicit and reproducible across Docker and Apptainer runs.

| Requirement | Practical Guidance |
|---|---|
| **Cells are observations (`.obs`)** | Unique cell barcodes must live in `.obs_names`; multimodal `MuData` modalities should align over the shared cell universe. |
| **Features are variables (`.var`)** | Genes (`rna`), peaks/regions (`atac`), or surface proteins (`adt`) live in `.var_names`. |
| **Explicit modalities** | Use canonical lowercase modality names (`rna`, `atac`, `adt`) when constructing `MuData` objects and `dataset.yaml`. |
| **`batch_key` in `.obs`** | String or categorical column naming donor, chemistry, sequencing lane, or site (`>= 2` distinct groups required for batch-correction metrics). |
| **`cell_type_key` in `.obs`** | String or categorical column naming biological cell states (`>= 2` distinct groups required for supervised bio-conservation and label-conditioned batch metrics). |
| **Matrix state** | Match the statistical assumptions of your chosen models (raw integer counts for count-based VAEs like `MultiVI`/`TotalVI`/`Cobolt`; log-normalized features or configurable preprocessing for linear/factor models like `PCA`/`MOFA`). |

---

## Raw Counts, Normalization, and Highly Variable Features

Different integration models make different distributional assumptions:

- **Probabilistic count models (`MultiVI`, `TotalVI`, `Cobolt`)** generally expect raw or count-like non-negative matrices.
- **Factor and linear baselines (`PCA`, `MOFA`, `MOFA-Cpu`, `Mowgli`)** often operate on normalized, log-transformed, and HVG-filtered matrices—either prepared upstream in your notebook or configured via `model.yaml` / `jobs[].preprocessing` overrides (`n_top_genes`, `normalization_target_sum`, `log_normalization`, `scale`).

Keep your upstream curation notebook alongside `dataset.yaml` so your exact filtering thresholds and matrix states are documented for your Methods section.

---

## Metadata Columns and Honest Metric Gating (`MetricPlan`)

Standardize your batch and biological label columns as clean strings or categoricals before saving:

```python
adata.obs["batch"] = adata.obs["donor_id"].astype(str)
adata.obs["cell_type"] = adata.obs["manual_annotation"].astype(str)
```

- **Good `batch` values**: `donor_1`, `donor_2`, `10x_v3`, `site_leuven`.
- **Good `cell_type` values**: `CD4 T`, `CD8 T`, `B cell`, `CD14 Monocyte`, `NK`.
- Avoid mixed Python object types, `NaN` holes, or accidental whitespace variants.

> **What happens if `batch` or `cell_type` is missing?**
> Models still train and produce `embeddings.h5` normally! During post-run `scIB` evaluation, `MetricPlan` (`multiverse/evaluation/metric_plan.py`) checks whether each key exists in `.obs` and contains **at least 2 distinct groups**. If a key is absent or single-valued, Multiverse skips the inapplicable metric family and reports **`N/A`** with a clear human-readable reason in `evaluation_report.json` and the GUI—it **never** fabricates random placeholder labels.

---

## Recipe 1: Single-Modality RNA (`AnnData` `.h5ad`)

```python
from pathlib import Path
import scanpy as sc
import yaml

adata = sc.read_h5ad("notebooks/processed_pbmc.h5ad")
adata.obs["batch"] = adata.obs["donor_id"].astype(str)
adata.obs["cell_type"] = adata.obs["annotation"].astype(str)

# Example normalized state for linear/factor baselines:
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=3000)

dataset_dir = Path("store/datasets/pbmc_rna")
data_dir = dataset_dir / "data"
data_dir.mkdir(parents=True, exist_ok=True)
adata.write_h5ad(data_dir / "rna.h5ad")

manifest = {
    "name": "PBMC RNA",
    "omics": ["rna"],
    "raw_files": {"rna": "data/rna.h5ad"},
    "metadata_keys": {"batch_key": "batch", "cell_type_key": "cell_type"},
}
with open(dataset_dir / "dataset.yaml", "w") as f:
    yaml.safe_dump(manifest, f, sort_keys=False)
```

---

## Recipe 2: Multimodal RNA + ATAC or CITE-seq RNA + ADT (`MuData` `.h5mu`)

When you already assemble a multimodal `MuData` object in Python, write `data/processed.h5mu` directly and use `processed_path` so registration fingerprints it immediately without a separate preprocessing step:

```python
from pathlib import Path
import mudata as md
import yaml

dataset_dir = Path("store/datasets/pbmc_multiome")
data_dir = dataset_dir / "data"
data_dir.mkdir(parents=True, exist_ok=True)

mdata = md.MuData({"rna": adata_rna, "atac": adata_atac})
mdata.obs["batch"] = adata_rna.obs["donor_id"].astype(str)
mdata.obs["cell_type"] = adata_rna.obs["cell_type"].astype(str)
mdata.write_h5mu(data_dir / "processed.h5mu")

manifest = {
    "name": "PBMC Multiome RNA+ATAC",
    "omics": ["rna", "atac"],
    "processed_path": "data/processed.h5mu",
    "metadata_keys": {"batch_key": "batch", "cell_type_key": "cell_type"},
}
with open(dataset_dir / "dataset.yaml", "w") as f:
    yaml.safe_dump(manifest, f, sort_keys=False)
```

*(For CITE-seq RNA + surface protein studies with `TotalVI`, use `{"rna": adata_rna, "adt": adata_adt}` and `omics: ["rna", "adt"]`.)*

---

## Register & Read Embeddings Back into Jupyter

Register via the GUI **Catalog** view or CLI (`uv run multiverse data register --slug pbmc_multiome`). After a benchmark run reaches `ARTIFACT_SUCCESS`, copy its bundle path from the results and load `/latent` back into Scanpy. The RNA modality must contain the same observations in the same order as the benchmark input.

```python
from pathlib import Path
import h5py
import mudata as md
import scanpy as sc

bundle_dir = Path("/path/to/promoted/bundle")

with h5py.File(bundle_dir / "embeddings.h5", "r") as f:
    latent = f["latent"][:]

mdata = md.read_h5mu("store/datasets/pbmc_multiome/data/processed.h5mu")
adata = mdata["rna"].copy()
assert adata.obs_names.equals(mdata.obs_names)
adata.obs[["batch", "cell_type"]] = mdata.obs[["batch", "cell_type"]]
adata.obsm["X_multiverse_multivi"] = latent

sc.pp.neighbors(adata, use_rep="X_multiverse_multivi")
sc.tl.umap(adata)
sc.pl.umap(adata, color=["batch", "cell_type"])
```

---

## Publishing Checklist

Archive these artifacts alongside your manuscript:

- The curation notebook/script and `dataset.yaml` (whose SHA-256 `content_digest` is stamped in every bundle);
- `run_manifest.yaml` (`schema_version: 2`);
- Verified run bundles (`uv run multiverse verify <bundle-dir>`) or `.tar.gz` exports (`uv run multiverse bundle export`);
- `evaluation_report.json` and statistical tables from `uv run multiverse report --latex`.
