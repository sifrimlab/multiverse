# Models Glossary

This reference summarizes the **seven built-in integration model packages** distributed under `store/models/`. Every package targets **Contract v2** (`contract_version: 2.0.0`), ships both a `Dockerfile` and an Apptainer `Singularity.def` for Docker-free HPC execution, and exposes a JSON Schema (`hyperparameters.schema.json`) that renders typed controls in the Streamlit **Configure** view.

> **Note on seeds:** Seed-like fields are controlled automatically through the manifest's `global_seed` via `SPEC-01` HKDF-SHA256 seed derivation (`/run/job_spec.json:seeds`), ensuring reproducible replicates across Docker and Apptainer.

---

## Summary Matrix

| Slug | Display Name | Supported Omics | GPU (`Singularity.def`) | Method Family |
|---|---|---|---|---|
| `pca` | `PCA` | `any` | CPU | Linear principal components (`scanpy`). |
| `mofa` | `MOFA` | `any` | CPU / CUDA | Multi-Omics Factor Analysis (`MOFA+` / `muon`). |
| `mofa-cpu` | `MOFA-Cpu` | `any` | CPU | Lightweight CPU-only build of `MOFA+`. |
| `multivi` | `MultiVI` | `rna`, `atac` | GPU (`--nv`) | Deep variational autoencoder (`scvi-tools`). |
| `totalvi` | `TotalVI` | `rna`, `adt` | GPU (`--nv`) | Joint RNA + CITE-seq protein VAE (`scvi-tools`). |
| `mowgli` | `Mowgli` | `any` | CPU / CUDA | Non-negative matrix factorization + Optimal Transport. |
| `cobolt` | `Cobolt` | `rna`, `atac` | GPU (`--nv`) | Multimodal hierarchical Bayesian generative model. |

---

## `PCA` (`pca`)

Principal Component Analysis is the fast linear baseline. It concatenates available `MuData` modalities (using `highly_variable` features when flagged, otherwise the full matrix) and projects cells into a low-dimensional orthogonal subspace.

- **Supported omics**: `any`
- **Self-reported metric**: `total_variance` (sum of explained variance ratios)

| Parameter | Default | Meaning |
|---|---:|---|
| `n_components` | `50` | Number of principal components (`latent` width). |
| `device` | `cpu` | Execution device (`cpu`). |
| `umap_color_type` | `cell_type` | `.obs` column used for optional `/output/umap.png` preview. |

---

## `MOFA` (`mofa`) & `MOFA-Cpu` (`mofa-cpu`)

[MOFA+](https://link.springer.com/article/10.15252/msb.20178124) (via `muon` / `mofapy2`) decomposes multimodal matrices into shared and modality-specific latent factors.

- **`mofa`**: Full GPU-capable build (`device: cuda` supported).
- **`mofa-cpu`**: Slim CPU-only container build ideal for CPU Slurm partitions and fast CI/cluster SIF materialization without CUDA libraries.
- **Supported omics**: `any`
- **Self-reported metric**: `total_variance`

| Parameter | Default | Meaning |
|---|---:|---|
| `n_factors` | `20` | Number of latent factors to infer. |
| `n_iterations` | `5000` | Maximum variational inference iterations. |
| `device` | `cpu` | `cpu` or `cuda` (`mofa` image). |
| `umap_color_type` | `cell_type` | `.obs` column for `/output/umap.png`. |

---

## `MultiVI` (`multivi`)

[MultiVI](https://www.nature.com/articles/s41592-023-01909-9) (`scvi-tools`) is a deep variational model for paired and partially paired single-cell RNA + ATAC multiome studies (with optional protein data when present). Expects count-like matrices.

- **Supported omics**: `rna`, `atac`
- **Self-reported metrics**: `silhouette_score` (when labels exist) and `scvi-tools` training history

| Parameter | Default | Meaning |
|---|---:|---|
| `latent_dimensions` | `20` | Dimensionality of the shared latent space. |
| `max_epochs` | `400` | Maximum training epochs. |
| `learning_rate` | `"0.001"` | Optimizer learning rate (quote as string in Manifest v2). |
| `device` | `cpu` | `cpu`, `cuda`, or `cuda:0` (set `gpu: true` on the job for GPU passthrough). |
| `umap_color_type` | `cell_type` | `.obs` column for `/output/umap.png`. |

---

## `TotalVI` (`totalvi`)

[TotalVI](https://www.nature.com/articles/s41592-020-01050-x) (`scvi-tools`) models paired RNA gene expression and antibody-derived protein tags (CITE-seq), accounting for protein background noise and batch effects. Expects raw counts.

- **Supported omics**: `rna`, `adt`
- **Self-reported metrics**: `elbo_train`, `reconstruction_loss_train`

| Parameter | Default | Meaning |
|---|---:|---|
| `latent_dimensions` | `20` | Dimensionality of the joint RNA+ADT latent representation. |
| `max_epochs` | `400` | Maximum training epochs. |
| `learning_rate` | `"0.001"` | Optimizer learning rate (quote as string in Manifest v2). |
| `device` | `cpu` | `cpu`, `cuda`, or `cuda:0` (set `gpu: true` on the job for GPU passthrough). |
| `umap_color_type` | `cell_type` | `.obs` column for `/output/umap.png`. |

---

## `Mowgli` (`mowgli`)

[Mowgli](https://www.nature.com/articles/s41467-023-43019-2) combines integrative Non-Negative Matrix Factorization with entropy-regularized Optimal Transport for interpretable multimodal cell embeddings.

- **Supported omics**: `any`
- **Self-reported metric**: `ot_loss` (final optimal-transport objective)

| Parameter | Default | Meaning |
|---|---:|---|
| `latent_dimensions` | `20` | Number of integrative latent dimensions. |
| `optimizer` | `adam` | Inner optimization algorithm. |
| `learning_rate` | `"0.001"` | Optimizer learning rate. |
| `tol_inner` | `"0.000001"` | Inner-loop convergence tolerance (`1e-6`; quote as plain decimal string in Manifest v2). |
| `max_iter_inner` | `500` | Maximum inner optimization iterations. |
| `device` | `cpu` | `cpu` or `cuda`. |
| `umap_color_type` | `cell_type` | `.obs` column for `/output/umap.png`. |

---

## `Cobolt` (`cobolt`)

[Cobolt](https://link.springer.com/article/10.1186/s13059-021-02556-z) integrates multimodal RNA + ATAC single-cell count matrices using a hierarchical Bayesian multimodal variational autoencoder.

- **Supported omics**: `rna`, `atac`
- **Self-reported metric**: `loss` (training loss + per-epoch loss stream via `EpochLogger`)

| Parameter | Default | Meaning |
|---|---:|---|
| `latent_dimensions` | `20` | Size of the learned shared latent space. |
| `num_epochs` | `200` | Number of training epochs. |
| `learning_rate` | `"0.001"` | Training learning rate (quote as string in Manifest v2). |
| `device` | `cpu` | `cpu`, `cuda`, or `cuda:0` (set `gpu: true` on the job for GPU passthrough). |
| `umap_color_type` | `cell_type` | `.obs` column for `/output/umap.png`. |
