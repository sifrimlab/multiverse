# Streamlit GUI Reference

`make gui` serves `multiverse/gui_v2.py` on `http://localhost:28501` (or `STREAMLIT_PORT` in `.env`). The GUI is a thin presentation client over `multiverse.app`—the exact same services consumed by the CLI—and imports nothing else from the package (enforced in CI by `test_import_boundaries.py`). Runs execute in the background kernel daemon (`multiverse daemon start`) or as detached Slurm submissions, so closing your browser tab never interrupts running experiments.

On a remote HPC node, bind localhost and forward the port over SSH:

```bash
uv run python -m streamlit run multiverse/gui_v2.py --server.address 127.0.0.1 --server.port 28501
ssh -J <user>@<login-node> -L 28501:127.0.0.1:28501 <user>@<compute-node>
```

---

## Runtime Switch (`Docker | Apptainer`) & Daemon Architecture

The sidebar's top-level **Runtime** toggle (**Docker** | **Apptainer**) adapts every view in the application and persists per state root (`<state_root>/gui.json`):

```mermaid
flowchart LR
    classDef ui fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a

    SW{"Sidebar Runtime Switch<br/>(Saved in {state_root}/gui.json)"}:::ui

    SW -->|Docker Mode| DM["Docker Daemon (kernel.sock)<br/>• Catalog: Build Docker images<br/>• Run: RealDockerEngine<br/>• Report: Docker evaluation image<br/>• Services: MLflow/Optuna Docker"]:::docker
    SW -->|Apptainer Mode| AM["Apptainer Daemon OR Slurm<br/>• Catalog: Build Apptainer SIFs<br/>• Run: Local node OR Slurm (hpc submit)<br/>• Report: Apptainer evaluation.def SIF<br/>• Services: MLflow/Optuna SIFs"]:::hpc

    DM --> APP["multiverse.app.gui_api<br/>Shared Catalog · Plan · Index"]:::control
    AM --> APP
```

Under the Runtime switch, the sidebar displays live prerequisite checks (Docker daemon in Docker mode; `apptainer` binary plus `sbatch`/`sacct` for Slurm in Apptainer mode) and daemon controls:

- **Start `<runtime>` daemon** when no daemon is active (Apptainer mode offers *Accept degraded images*, enabled by default for `.def`-built SIFs).
- A clear mismatch banner if a running daemon serves the opposite backend (one daemon locks one backend in `daemon.json`).
- **Stop daemon** (disabled while runs are active).

| View | Docker Mode | Apptainer Mode |
|---|---|---|
| **Catalog** | Shows each model's Docker image (`built` / `missing`); **Build Docker images** (`model build`). | Shows each model's SIF (`strict`, `degraded`, `pulled by digest`, `missing`); **Build Apptainer SIFs** (`model build-sif`). |
| **Configure** | Emits Manifest v2 YAML with `backend: docker`. | Emits Manifest v2 YAML with `backend: apptainer`. |
| **Run** | Plans for Docker, offers missing image builds, previews broker RAM/GPU waves, submits to the Docker daemon. | Plans for Apptainer, offers missing SIF builds, names degraded jobs, and submits either to **this node (daemon)** or **Slurm** (`hpc submit`, detached). |
| **Results** | Lists runs for Docker (with checkbox to view all runtimes). | Lists Apptainer runs plus **Slurm jobs** per workdir (status, **Collect**, **Cancel**, failure triage, bundle verification & downloads). |
| **Report** | Runs `multiverse eval` in the Docker evaluation container. | Runs `multiverse eval --backend apptainer` using `multiverse-evaluate.sif` (`docker-env/evaluation.def`, built on first use); evaluates both daemon launches and collected Slurm workdirs. |
| **Status** | Checks Docker daemon, kernel daemon, SQLite projection probe, MLflow & Optuna. | Checks Apptainer, Slurm binaries, kernel daemon, SQLite projection probe, MLflow & Optuna. |
| **Services (Sidebar)** | Builds/starts/stops MLflow UI & Optuna Dashboard as Docker containers. | Builds/starts/stops MLflow UI & Optuna Dashboard as Apptainer `.sif` containers. |

---

## Views and Bookmarkable Routes

Every view updates `?tab=<route>` in the browser URL bar for deep linking (legacy `?tab=` slugs redirect automatically):

| View | Route (Legacy Aliases) | Capabilities |
|---|---|---|
| **Catalog** | `catalog` (`registry`) | Browse datasets & models from `catalog/events.jsonl`; register from YAML path or form fields; preprocess raw-file datasets; compute SHA-256 fingerprints; build Docker images or Apptainer SIFs detached with live logs; deactivate assets from new plans without deleting past runs. |
| **Configure** | `configure` (`jobs`, `params`) | Omics compatibility matrix (`Compatible` / `Partial` / `Incompatible`); schema-driven hyperparameter forms; **hyperparameter tuning** (Optuna ranges, log scale, categorical choices, target metric, direction, trial count); replicates, GPU, `mem_limit`, and preprocessing overrides; load existing manifests; generate/save/download Manifest v2 YAML. |
| **Run** | `run` (`plan`, `execute`) | Edit/upload manifest; dry-run plan table (SPEC-01 job IDs, HKDF seeds, noun grades, claim boundary); pre-flight refusals & `.obs` label warnings; broker RAM ledger & admission wave preview; submit to daemon or Slurm; live launch monitor & event stream. |
| **Results** | `results` (`?run=<attempt>`) | Query rebuildable SQLite index; filter by state & hidden status; automated failure triage; cryptographic bundle verification; metrics charts, UMAP plots, searchable logs (`run.log`, `container.log`, `orchestrator.log`), provenance (`job_spec.json`), file downloads; **Hide** (journaled tombstone), **Cancel**, **Re-run**, **Sync to MLflow**, and **Open in MLflow**; Slurm workdir manager in Apptainer mode. |
| **Report** | `report` | Evaluate GUI launches, Slurm workdirs, or CLI `--output` directories; comparison tables (`mean ± SD` across replicates, `n=1` warnings), `scIB` SVG plots, CSV & LaTeX `booktabs` downloads. |
| **Analysis** | `analysis` (`mlflow`, `optuna`; `?experiment=`, `?study=`) | Native SQLite/store readers for MLflow experiments & runs and Optuna studies & trial charts (works even when the external UI containers are stopped), plus one-click links to open the full UIs. |
| **Status** | `status` | Runtime prerequisites, daemon health, host RAM/GPU resources, journal-to-SQLite projection drift probe, and service reachability. |
| **Settings** | `settings` | Configure MLflow tracking URI/UI URL, Optuna storage URI/dashboard URL, and Docker data root per state root. |

---

## Building Apptainer SIFs & Submitting to Slurm from the GUI

### Building SIFs (`Catalog → Build Apptainer SIFs`)

In Apptainer mode, select models (**Select all** or **Select missing**) and launch a detached background `multiverse model build-sif` job with streaming logs.

- **Auto mode** pulls from the pinned OCI digest when present in the catalog (strict Grade 4 provenance, `ADR 0002`), otherwise builds from `Singularity.def` or the local Docker daemon (degraded Grade 3 provenance).
- **HPC quota tip**: All seven built-in SIFs total ~20 GB. Start the GUI on a compute node with `MULTIVERSE_SIF_DIR` (and `APPTAINER_CACHEDIR`) pointed at scratch storage and `APPTAINER_TMPDIR` on fast node-local disk (`$TMPDIR`).

### Slurm Execution (`Run → Run on → Slurm`)

In Apptainer mode, selecting **Slurm** runs `multiverse hpc submit` detached so jobs and Optuna sweep drivers outlive browser refreshes. Enter your shared `workdir`, `partition`, `account`, optional `clusters`, `qos`, `time`, `memory`, `CPUs`, and `GPUs` (or choose `local-batch` to test frozen-job execution serially on the current node).

Open **Results → Slurm jobs** to inspect completed `result.json` files without polling Slurm unnecessarily, click **Collect** (`multiverse hpc collect`) to reconcile `sacct` accounting and populate the workdir's launch cohort, and evaluate directly in **Report**.

---

## Containerized MLflow and Optuna Services (Sidebar)

The sidebar's **Services** panel builds, starts, and stops MLflow UI (`:25000`) and Optuna Dashboard (`:28080`) using the active runtime:

- **Docker mode**: `docker-env/mlflow.Dockerfile` and `docker-env/optuna.Dockerfile`.
- **Apptainer mode**: `docker-env/mlflow.def` and `docker-env/optuna.def` (built into `$MULTIVERSE_SIF_DIR`).

Both bind `127.0.0.1` on the GUI host and read the SQLite stores configured in **Settings** (`<state_root>/kernel/optuna.db` and the state-root MLflow database). On remote cluster nodes, forward ports `25000` and `28080` over SSH alongside `28501`—or inspect runs directly in the **Analysis** view with zero extra ports.

---

## Common Issues

| Symptom | Likely Cause | What to Do |
|---|---|---|
| `"The daemon serves Docker, not Apptainer"` | One daemon runs one backend (`daemon.json`). | Stop the daemon in the sidebar, switch Runtime, and start the matching daemon. |
| `"no Apptainer SIF and no pinned image digest"` | Apptainer never pulls mutable tags. | Open **Catalog → Build Apptainer SIFs** for the selected model. |
| Catalog empty after upgrading from `< 0.3.0` | Legacy SQLite registries are not read directly. | Run `uv run multiverse migrate --state-root <root>` once. |
| **Analysis** shows no MLflow runs yet | Runs have not been projected to the active MLflow store. | In **Results**, click **Sync to MLflow** on completed bundles. |

## Scale Benchmark

`python -m tests.fixtures.scale_state --root <dir> --time` seeds 100 datasets, 50 models, 1,000 runs, and two Slurm workdirs through the platform's canonical writers and times every view across both runtimes (budget: `< 3 s` per view; `< 1.1 s` measured on VSC wICE).
