# Evaluation Metrics

This reference explains the biological conservation and technical batch-correction metrics Multiverse computes to compare multimodal integration models, how metadata eligibility gating (`MetricPlan`) works, and how replicate uncertainty is reported.

---

## Containerized `scIB` Scoring Across Docker and Apptainer

Cross-model evaluation runs inside a dedicated container (`multiverse eval --backend auto`) rather than inside individual model containers:

- **Docker mode**: `multiverse-evaluate` built from `docker-env/evaluation.Dockerfile`.
- **Apptainer / HPC mode**: `multiverse-evaluate.sif` built automatically on first use from `docker-env/evaluation.def` (packaging Python `scib-metrics` plus conda-forge R and `kBET`).
- **Host fallback**: `--backend host` when `multiverse[eval]` is installed (`make setup`).

Promoted model bundles are mounted **read-only** so scoring never modifies validated training artifacts.

---

## Metadata Keys & Honest Eligibility Gating (`MetricPlan`)

Evaluation consumes the `.obs` columns registered in each dataset's `dataset.yaml` (`metadata_keys`):

| Metadata Key | Biological Meaning | Eligibility Requirement (`MetricPlan`) |
|---|---|---|
| `cell_type_key` (mapped to `label_key` in `scIB`) | Ground-truth or curated biological cell state (e.g. `CD4 T`, `B cell`, `NK`). | Present in `.obs` with **$\ge 2$ distinct groups** → enables **Bio-conservation** metrics. |
| `batch_key` | Experimental batch, donor, chemistry, sequencing lane, or site. | Both `batch_key` **and** `cell_type_key` present in `.obs` with **$\ge 2$ distinct groups** each → enables **Batch-correction** metrics (several batch metrics, such as per-label `kBET` and graph connectivity, condition on cell labels). |

> **No fabricated placeholder labels:** Whenever a required key is missing or contains fewer than 2 distinct values, `MetricPlan` (`multiverse/evaluation/metric_plan.py`) omits that `scIB` family and stamps **`N/A`** with a clear human-readable explanation in `evaluations/<member_id>.json` and `evaluation_report.json`. Multiverse never invents random dummy labels.

---

## Metric Families ([`scib-metrics`](https://scib-metrics.readthedocs.io/en/stable/api.html))

### 1. Bio-Conservation Metrics (Higher = Better Biological Structure)

Measure how faithfully the integrated latent embedding (`embeddings.h5:/latent`) preserves biological cell populations:

- **Cluster agreement (`ARI`, `NMI` via Leiden clustering)**: Agreement between unsupervised clusters on the latent neighbor graph and annotated `cell_type_key` labels.
- **Silhouette label (`ASW label`)**: Compactness and separation of annotated cell types in latent space.
- **Cell-type LISI (`cLISI`) / Isolated label scores**: Local neighborhood purity and preservation of rare or batch-specific cell populations.

### 2. Batch-Correction Metrics (Higher = Better Technical Mixing)

Measure how effectively technical donor/chemistry variation (`batch_key`) is mixed within shared biological states:

- **Silhouette batch (`ASW batch`)**: Absence of batch-driven separation within cell types.
- **Integration LISI (`iLISI`) & `kBET`**: Local batch mixing in k-nearest-neighbor neighborhoods.
- **Graph connectivity / PCR comparison**: Connectedness of same-cell-type subgraphs across batches and reduction in variance explained by technical batch.

### Interpreting the Trade-Off

Always interpret bio-conservation and batch-correction families **together**:

- A trivial over-correcting model can achieve high batch mixing by collapsing distinct cell types together (low bio-conservation).
- An under-correcting model can preserve cell-type clusters within each donor while leaving strong donor separation (low batch correction).

---

## Statistical Comparison Across Replicates (`multiverse report`)

Single training runs cannot distinguish genuine algorithmic gains from random initialization noise. When you configure `replicates: N` ($N \ge 2$) in `run_manifest.yaml`:

- `multiverse report` aggregates replicate scores into **`mean ± SD`** per `(dataset, model, metric)`.
- Single-seed runs are stamped **`"n=1: no uncertainty estimate"`** (including a footnote in `--latex` `booktabs` exports).
- Pairwise model comparisons run an **exact unpaired permutation test** over replicate scores with **Holm family-wise error correction** per metric family.

---

## Model-Reported Training Telemetry (`metrics.json`)

Before cross-model `scIB` evaluation, individual model wrappers also record internal training diagnostics to `/output/metrics.json` (and `/output/metrics.jsonl` via `EpochLogger`):

| Model Package | Typical Self-Reported Telemetry | Appropriate Use |
|---|---|---|
| `PCA` | `total_variance` | Explained variance sanity check & single-model sweeps. |
| `MOFA` / `MOFA-Cpu` | `total_variance` | Factor variance diagnostics. |
| `MultiVI` | `silhouette_score`, `elbo` history | Convergence monitoring & MultiVI Optuna tuning. |
| `TotalVI` | `elbo_train`, `reconstruction_loss_train` | Convergence monitoring & TotalVI Optuna tuning. |
| `Mowgli` | `ot_loss` | Optimal-transport convergence monitoring. |
| `Cobolt` | `loss` | Hierarchical ELBO loss convergence. |

Self-reported losses live on incompatible mathematical scales across model families—use them to diagnose convergence or drive within-model Optuna sweeps, and rely on `scIB` cohort evaluations for cross-model rankings.
