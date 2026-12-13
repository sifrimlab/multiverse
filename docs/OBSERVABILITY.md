# Observability (MLflow & Optuna)

Multiverse treats **MLflow** and **Optuna Dashboard** as rich interactive **projections** over your experiments—never as single points of failure. Every run writes self-contained local artifacts (`artifact_manifest.json`, `metrics.json`, `metrics.jsonl`) first, reaching `ARTIFACT_SUCCESS` even if tracking servers are offline or compute nodes are air-gapped.

As of `0.3.0`, both observability services run across **three deployment modes** so Docker workstations and Docker-free Apptainer HPC clusters have full feature parity:

1. **Docker Compose / Docker Containers** (`docker-env/mlflow.Dockerfile`, `docker-env/optuna.Dockerfile`)
2. **Apptainer `.sif` Containers** (`docker-env/mlflow.def`, `docker-env/optuna.def` — managed right from the GUI sidebar!)
3. **Host-Native Foreground Processes or Serverless SQLite Sync** (`make mlflow-host`, `make optuna-host`, `multiverse maintain mlflow-sync`)

---

## Multi-Runtime Observability Architecture

```mermaid
flowchart LR
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef proj fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,stroke-dasharray: 5 3,color:#111827
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b

    subgraph RUN["Model & Sweep Execution"]
        direction TB
        CONT["Model Container<br/>EpochLogger -> metrics.jsonl<br/>+ metrics.json"]:::control
        BUND[("Immutable Bundle<br/>store/artifacts/.../attempt-{id}/")]:::truth
        SWP["SweepService / hpc submit<br/>Optuna Study Driver"]:::control
        CONT --> BUND
    end

    subgraph STORES["Backing SQLite & Artifact Stores"]
        direction TB
        MDB[("MLflow SQLite DB<br/>+ adjacent artifacts/")]:::proj
        ODB[("Optuna SQLite DB<br/>optuna.db")]:::proj
    end

    subgraph UIS["Three Ways to Serve the UIs (:25000 & :28080)"]
        direction TB
        U_D["1. Docker Compose / GUI Docker<br/>mlflow.Dockerfile & optuna.Dockerfile"]:::docker
        U_A["2. GUI Apptainer Mode (No Docker)<br/>mlflow.def & optuna.def SIFs"]:::hpc
        U_H["3. Host-Native / Built-in GUI<br/>make mlflow-host · make optuna-host<br/>GUI Analysis View (direct DB read)"]:::proj
    end

    CONT -.->|live HTTP stream when reachable| MDB
    BUND -->|Results 'Sync to MLflow' or<br/>maintain mlflow-sync| MDB
    SWP --> ODB

    MDB --> U_D
    MDB --> U_A
    MDB --> U_H
    ODB --> U_D
    ODB --> U_A
    ODB --> U_H
```

---

## Starting the Services

Default ports use high numbers (`MLFLOW_PORT=25000`, `OPTUNA_PORT=28080`, `STREAMLIT_PORT=28501`, configurable in `.env`) to avoid collisions on shared lab servers.

=== "1. Docker Workstation (`docker compose`)"

    ```bash
    make services-up
    make status                                # inspect running containers & ports
    curl -sf http://localhost:25000/health     # verify MLflow
    curl -sf http://localhost:28080/           # verify Optuna Dashboard
    # Stop when finished:
    make services-down
    ```

=== "2. Apptainer SIFs (GUI Sidebar, No Docker)"

    1. Launch the GUI (`make gui`) and set the sidebar **Runtime** switch to **Apptainer**.
    2. Expand **Services** in the sidebar.
    3. Click **Build** (once) and **Start** for MLflow UI and Optuna Dashboard. Multiverse builds `mlflow.sif` and `optuna.sif` from `docker-env/mlflow.def` and `docker-env/optuna.def` into `$MULTIVERSE_SIF_DIR` and binds `127.0.0.1:25000` and `127.0.0.1:28080`.
    4. Even with both UI containers stopped, the GUI's **Analysis** tab reads the underlying SQLite stores directly!

=== "3. Host-Native Foreground Processes (No Containers)"

    ```bash
    make setup-services
    # Terminal 1:
    make mlflow-host
    # Terminal 2:
    make optuna-host
    ```

---

## MLflow Projection & Serverless HPC Sync

### Live Workstation Tracking vs. Air-Gapped / Strict Runs

- **Live streaming (open network)**: On local Docker workstations with an active tracking server, the orchestrator opens a parent MLflow run before launch, forwards `MLFLOW_TRACKING_URI` (rewriting `localhost` to `host.docker.internal` on Linux) and `MLFLOW_RUN_ID`, and `multiverse.worker.EpochLogger` streams per-epoch losses live while always writing a local `/output/metrics.jsonl` sidecar. If MLflow is unreachable—or network isolation (`--network none`) is enforced—`EpochLogger` silently falls back to `metrics.jsonl` and never fails a scientific run.
- **Post-run & Serverless Cluster Sync (`maintain mlflow-sync`)**: On air-gapped Slurm clusters or after strict network-isolated runs, sync any promoted bundle directly into a SQLite MLflow store **with no MLflow server running**:

```bash
uv run multiverse maintain mlflow-sync \
  --bundle <bundle-dir> \
  --tracking-uri sqlite:////scratch/project/mlflow.db
```

Key guarantees of `mlflow-sync` (and the GUI **Results → Sync to MLflow** button):

- **Idempotent per attempt**: Synced runs are tagged with `multiverse.physical_attempt_id`, so clicking Sync multiple times updates/reuses the attempt's MLflow run instead of creating duplicates.
- **Full resolved hyperparameters**: Extracts the model name, version, seed, and full hyperparameter map (including schema defaults) from `job_spec.json` after verifying `params_hash`, so sweep trials are cleanly distinguishable in parallel-coordinates plots.
- **Clean artifact placement**: Stores MLflow artifacts next to the SQLite database (or in `$MULTIVERSE_MLFLOW_ARTIFACTS`) rather than polluting `./mlruns` inside your git checkout.

---

## Optuna Study Model

Any Manifest v2 job with a `sweep:` block executes as an Optuna study (`multiverse/sweep.py`) across **both** the local daemon (`multiverse runs submit` / `multiverse run`) and Slurm (`multiverse hpc submit`):

| Concept | Behavior |
|---|---|
| **Default storage** | `<state_root>/kernel/optuna.db` (or `<workdir>` for resumable Slurm sweeps), overridable via `sweep.storage` or GUI **Settings**. |
| **Trial identity** | Every sampled trial is planned as a first-class `PlannedJob` with its own canonical SPEC-01 `job_id`, HKDF seed table, and immutable bundle. |
| **Objective metric** | Dotted key into the trial bundle's metrics (e.g. `model_metrics.elbo` or `model_metrics.total_variance`). |

---

## Troubleshooting

| Symptom | Likely Cause | What to Do |
|---|---|---|
| **Open MLflow** disabled in GUI sidebar | MLflow service container/SIF is not started. | Sidebar → **Services**: click **Build** (first time), then **Start**—or inspect runs directly in **Analysis**. |
| **Analysis** shows no MLflow experiments | Completed bundles have not been projected to the configured store yet. | Open **Results**, select a bundle, and click **Sync to MLflow** (or run `uv run multiverse maintain mlflow-sync`). |
| Duplicate runs in MLflow from custom model | Custom container called `mlflow.start_run()` directly instead of attaching to `MLFLOW_RUN_ID`. | Use `EpochLogger` from `multiverse.worker`. |
| First `mlflow-sync` on Lustre/GPFS feels slow | Initial SQLite schema creation + MLflow migration on parallel filesystems takes ~1–2 min. | Normal on first creation; subsequent syncs complete much faster, or place `mlflow.db` on low-latency storage. |
