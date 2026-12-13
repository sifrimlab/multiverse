# Architecture

This page is the architectural blueprint for Multiverse (`0.3.0+`), written for MLOps/platform engineers, research software engineers, and scientists who want to understand how the platform records provenance and checks reproducibility across **Docker workstations**, **local Apptainer servers**, and **Slurm HPC clusters**.

---

## Six Core Design Principles

1. **Every capability lives once in `multiverse.app`**: The CLI (`multiverse.cli`) and Streamlit GUI (`multiverse/gui_v2.py`) are thin presentation adapters over shared application services. Neither owns business logic or container supervision.
2. **Two append-only truths, derived projections**:
   - Asset registration truth is an append-only, hash-chained event log (`<state_root>/catalog/events.jsonl`).
   - Run truth is an append-only kernel journal (`<state_root>/kernel/journal/`) paired with immutable promoted artifact bundles (`store/artifacts/`).
   - SQLite (`<state_root>/kernel/multiverse_state.db`), MLflow, and Optuna are **rebuildable projections**—never sources of scientific truth.
3. **One container executor, pluggable `ContainerEngine`**: Docker (`RealDockerEngine`) and Apptainer (`LocalApptainerEngine`) share the exact same `MvdContainerExecutor`, `DockerSupervisor`, `ResourceBroker`, cancellation saga, and `PromotionSaga`—wired in a single composition root (`multiverse.app.compose.build_kernel`).
4. **Schedulers are never executors ("Resolve-on-Submit, Execute-from-Frozen")**: On HPC clusters, Slurm does not run a separate orchestrator that re-resolves tags or seeds. `multiverse hpc submit` freezes every decision once on the submitting host into `frozen.json`; each Slurm allocation uses the same frozen-job execution path (`multiverse run-local`) as the local scheduler adapters. Compare result-bearing artifacts using `payload_digest`.
5. **Single OCI source of truth & dual-digest provenance (`ADR 0002`)**: Strict runs derive both Docker containers and Apptainer `.sif` files from one pinned OCI manifest digest (`name@sha256:...`). Apptainer bundles record both the runtime SIF SHA-256 witness and `built_from = <source_oci_digest>`, checked before promotion.
6. **Honest enforceability**: Rootless Apptainer on shared clusters cannot always enforce every kernel namespace or cgroup cap that a root Docker daemon enforces. `LocalApptainerEngine` probes real host capabilities up front—refusing unenforceable isolation under `--strict`, or stamping exact enforced vs. unenforced facts in degraded mode.

---

## Layered System Schematic

```mermaid
flowchart TB
    classDef ui fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef proj fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,stroke-dasharray: 5 3,color:#111827
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e

    subgraph T1["Tier 1 — Thin Presentation Adapters (CI Import-Boundary Enforced)"]
        direction LR
        CLI["Canonical CLI<br/>(multiverse.cli)"]:::ui
        GUI["Streamlit GUI v2 (gui_v2.py)<br/>Runtime Switch: Docker | Apptainer"]:::ui
    end

    subgraph T2["Tier 2 — Unified Application Layer (multiverse.app)"]
        direction LR
        SVC_CAT["CatalogService<br/>Register · Fingerprint · Build"]:::control
        SVC_PLAN["PlanService<br/>Manifest v2 · SPEC-01 IDs & Seeds"]:::control
        SVC_ADM["AdmissionPreview<br/>Scratch Broker Dry-Run"]:::control
        SVC_RUN["RunService & SweepService<br/>Submit · Resume · Hide · Optuna"]:::control
        SVC_HPC["HPC Frozen Service<br/>freeze() -> frozen.json -> collect"]:::control
        SVC_EVAL["Eval, Report & Verify<br/>scIB Cohorts · Perm Tests · Audit"]:::control
    end

    subgraph T3A["Tier 3A — Kernel Control Plane (compose.build_kernel)"]
        direction TB
        KC["KernelClient RPC<br/>SocketClient (kernel.sock) | InProcessClient"]:::control
        KERN["mvd Kernel + ResourceBroker<br/>State Machine · RAM/GPU Ledger · Boot Recovery"]:::control
        EXEC["MvdContainerExecutor + DockerSupervisor<br/>Contract v2 Layout · Cancel Saga · Dual-Digest Check"]:::gate
        ENG_D["RealDockerEngine<br/>Docker Daemon · Labels & Leases"]:::docker
        ENG_A["LocalApptainerEngine<br/>Detached setsid Wrapper · Isolation Probe · SIF Cache"]:::hpc
        PROM["PromotionSaga<br/>Semantic Validation & Atomic Rename"]:::gate
    end

    subgraph T3B["Tier 3B — HPC Scheduler Seam (multiverse.scheduler)"]
        direction TB
        SCHED["SchedulerAdapter<br/>SlurmAdapter (sbatch/sacct/scancel) | LocalBatchAdapter"]:::hpc
        NODE["Compute Node Allocation (Air-Gapped)<br/>multiverse run-local frozen.json + $TMPDIR SIF Staging"]:::hpc
    end

    subgraph T4["Tier 4 — Authoritative Truths vs. Derived Projections"]
        direction LR
        CAT_LOG[("Catalog Log (Authoritative)<br/>catalog/events.jsonl")]:::truth
        JRN[("Kernel Journal (Authoritative)<br/>kernel/journal/")]:::truth
        ART[("Artifact Store (Scientific Record)<br/>store/artifacts/{job}/attempt-{id}/")]:::truth
        IDX[("SQLite Run Index (Rebuildable)<br/>kernel/multiverse_state.db")]:::proj
        OBS[("Observability UIs (Projections)<br/>MLflow & Optuna (Docker / SIF / Host)")]:::proj
    end

    CLI --> T2
    GUI --> T2

    SVC_CAT --> CAT_LOG
    SVC_RUN --> KC
    KC --> KERN
    KERN --> EXEC
    EXEC --> ENG_D
    EXEC --> ENG_A
    ENG_D --> PROM
    ENG_A --> PROM

    SVC_HPC --> SCHED
    SCHED --> NODE
    NODE -.->|invokes identical executor| ENG_A

    KERN --> JRN
    PROM --> ART
    JRN -.->|projected / rebuilt| IDX
    ART -.->|projected / synced| IDX
    ART -.->|mlflow-sync| OBS
```

### Enforced Architectural Boundaries

CI tests enforce strict dependency rules so layers cannot tangle over time:

- **`tests/unit/test_import_boundaries.py` & `test_app_layer_boundaries.py`**:
  - `multiverse.cli` and `multiverse.gui_v2` import **only** `multiverse.app` and presentation libraries.
  - `multiverse.app` never imports `streamlit`, `argparse`, `rich`, or legacy runner modules.
  - `multiverse.mvd` (kernel) never imports `multiverse.apptainer` or `docker` SDK internals, and `multiverse.scheduler` never imports the kernel.
- **`tests/unit/test_app_compose.py`**: Kernels and container engines are wired in **one** composition root: `multiverse.app.compose.build_kernel`.
- **`tests/unit/test_sqlite_writer_isolation.py`**: Raw SQL mutations (`INSERT`, `UPDATE`, `DELETE`, `CREATE TABLE`) may appear **only** in the rebuildable index writer modules (`multiverse/index/` and `multiverse/index_projection.py`).

---

## State and Storage Model: Truths vs. Projections

Earlier versions of Multiverse split asset metadata across two overlapping SQLite files (`asset_registry.db` and a repo-root `multiverse_state.db`). As of `0.3.0`, all SQLite registries have been retired in favor of clean event sourcing:

```mermaid
flowchart LR
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef proj fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,stroke-dasharray: 5 3,color:#111827
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b

    REG["data register / model register<br/>model build-sif / GUI Catalog"]:::control -->|append hash-chained event| CLOG[("catalog/events.jsonl<br/>SOLE ASSET REGISTRY")]:::truth
    KRUN["mvd Kernel Execution<br/>+ tombstone_run (hide)"]:::control -->|append state & reservation events| KJRN[("kernel/journal/<br/>RUN & RESERVATION LEDGER")]:::truth
    KRUN -->|PromotionSaga atomic rename| BUND[("store/artifacts/{job}/attempt-{id}/<br/>IMMUTABLE SCIENTIFIC BUNDLES")]:::truth

    KJRN -.->|live projection or<br/>maintain rebuild-index| SQL[("kernel/multiverse_state.db<br/>Rebuildable SQLite Query Index")]:::proj
    BUND -.->|maintain rebuild-index| SQL
    BUND -.->|live tracking or<br/>maintain mlflow-sync| MLF[("MLflow Store<br/>Comparison Projection")]:::proj
    KRUN -.->|SweepService| OPT[("optuna.db<br/>Sweep Study Projection")]:::proj
```

| Store | Path under `<state_root>` | Role | Loss / Corruption Impact |
|---|---|---|---|
| **Catalog Event Log** | `catalog/events.jsonl` | **Authoritative** dataset & model registry (`dataset_registered`, `dataset_fingerprinted`, `model_registered`, `sif_materialized`, `asset_deactivated`). Hash-chained and file-locked; verify integrity with `multiverse catalog verify`. | Authoritative binding log (back up alongside `store/`). Pre-0.3.0 SQLite registries can be imported once via `multiverse migrate`. |
| **Kernel Journal** | `kernel/journal/` | **Authoritative** append-only run lifecycle log: state transitions, `RESERVATION_GRANTED` / `RESERVATION_RELEASED`, `TOMBSTONE` (hidden runs), and `LEGACY_IMPORT` records. | Feeds crash recovery on daemon boot and index reconstruction. |
| **Artifact Store** | `store/artifacts/<job>/attempt-<id>/` | **Authoritative** scientific record. Every bundle carries `artifact_manifest.json`, `artifact_manifest.sha256`, `job_spec.json`, `embeddings.h5`, and logs. Never mutated after promotion. | Auditable stand-alone with `multiverse verify` (requires zero database or daemon access). |
| **SQLite Run Index** | `kernel/multiverse_state.db` | **Derived projection** providing sub-second GUI/CLI filtering (`runs`, `hidden_runs`, `reservation_events`). | **Zero data loss.** Delete or rebuild anytime via `multiverse maintain rebuild-index`. |
| **MLflow & Optuna** | `mlflow.db` / `kernel/optuna.db` | **Derived comparison surfaces** for metric curves, parallel coordinates, and hyperparameter importance. | A run reaches `ARTIFACT_SUCCESS` even if MLflow is offline; backfill anytime with `multiverse maintain mlflow-sync`. |

---

## Dual-Runtime Execution: Docker vs. Apptainer

### Why Apptainer Is a `ContainerEngine`, Not a Second Executor

`MvdContainerExecutor` (`multiverse/mvd/docker_executor.py`, aliased from `MvdDockerExecutor`) is completely engine-agnostic: it performs broker admission, strict provenance checks, Contract v2 workspace preparation, container launch via `DockerSupervisor`, label-based reconciliation, output validation, dual-digest verification, and `PromotionSaga`.

To add Apptainer without duplicating state-machine logic, `LocalApptainerEngine` implements the `ContainerEngine` protocol (`launch`, `list_by_labels`, `inspect`, `logs`, `stop`, `kill`, `remove`, `sif_digest_for`), bridging daemonless Apptainer execution into the supervisor's daemon-shaped contract:

| Challenge in Daemonless Apptainer | How `LocalApptainerEngine` Solves It |
|---|---|
| **`apptainer exec` blocks synchronously** | Spawns a detached session (`setsid sh -c 'apptainer exec ... > container.log 2>&1; printf %s "$?" > exit.tmp && mv exit.tmp exit'`). Returns immediately with `apptainer-<physical_attempt_id>`. |
| **Orchestrator / GUI crash mid-run** | Because the wrapper runs in its own session/process group (`pgid`) and owns the atomic `exit` file, a restarted daemon reconciles live (`os.kill(pgid, 0)`) or finished runs without losing exit codes. |
| **Global crash-recovery query (`list_by_labels`)** | Maintains an atomic engine-global JSON registry at `<state_root>/apptainer/runs/<container_id>.json`. Entries are tombstoned (not unlinked) on removal so `sif_digest_for()` remains available during promotion. |
| **`$HOME` quota exhaustion on HPC** | Defaults `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` to `<state_root>/apptainer/{cache,tmp}` for OCI pulls. `MULTIVERSE_SIF_DIR` sets the output directory for definition-file builds and service or evaluation SIFs. |
| **Host environment leakage** | Launches with `--containall` / `--cleanenv` and never `chmod 0777`s shared HPC workspaces (Apptainer runs natively as the invoking user). The executor is the sole source of container env. |

### The Enforceability Matrix (`multiverse/apptainer/probe.py`)

Unlike a root Docker daemon, Apptainer's isolation guarantees depend on the host kernel's user-namespace, setuid, and cgroup v2 configuration. Multiverse **probes** capabilities against the SIF before execution and never claims an isolation boundary that was not enforced:

| Guarantee | Docker Engine | Apptainer Engine Probe & Policy |
|---|---|---|
| **Network isolation** | Enforced (`network_disabled=True`) | Tests `--net --network none`. Under `--strict`, refuses to run if unenforceable; in degraded mode, runs and stamps `runtime_environment.enforced.network_isolation = false`. |
| **Memory cap (`mem_limit`)** | Enforced by Docker cgroups | Checks cgroup v2 `memory` delegation + `--memory`. Records `mem_limit_enforced: bool` honestly. Under Slurm, `sacct` enforces allocation memory and reports OOM kills authoritatively. |
| **GPU passthrough** | `device_requests` (opt-in `gpu: true`) | Checks `nvidia-smi` + `--nv`. Records GPU model, driver, and CUDA runtime in `runtime_environment`. |
| **Filesystem & env isolation** | Isolated container rootfs | Always enforces `--containall` + explicit read-only binds + normalized `TZ=UTC`, `LC_ALL=C.UTF-8`, and HKDF-derived `PYTHONHASHSEED`. |

---

## HPC Cluster Seam: Resolve-on-Submit, Execute-from-Frozen

A batch scheduler like Slurm is asynchronous and queued; compute nodes are frequently air-gapped (no internet access to pull containers) and run hours after submission.

Instead of driving Apptainer remotely or re-resolving manifests inside a compute node (where a mutable tag or missing cache could cause silent divergence), Multiverse separates **resolution** from **scheduled execution**:

1. **On the submitting/login host (`multiverse hpc submit`)**:
   - `PlanService` expands the manifest into `PlannedJob` cells with canonical SPEC-01 `job_id`s and HKDF seed tables.
   - `multiverse.app.frozen.freeze()` materializes the SIF into the digest-keyed cache, runs the enforceability probe, verifies asset digests, journals a broker reservation in `--workdir`, and writes `frozen.json` with a `frozen_digest` checksum.
   - `SlurmAdapter` submits a lightweight `sbatch` script (honoring `--partition`, `--account`, `--qos`, `--clusters`, `--time-minutes`, `--mem-gb`, `--cpus-per-task`, `--gpus`, and per-job `slurm:` overrides).
2. **Inside the Slurm compute allocation (`multiverse run-local frozen.json`)**:
   - Makes **zero resolution decisions**: no network pulls, no tag lookups, no re-probing, no seed re-derivation.
   - Optionally stages the `.sif` to fast node-local scratch (`--stage-dir '$TMPDIR'`) and **re-verifies `sif_sha256`** after copy before execution.
   - Instantiates an allocation-local kernel with `LocalApptainerEngine`, runs `MvdContainerExecutor` + `PromotionSaga`, and writes `result.json` + the promoted bundle.
3. **Collection & Accounting Reconciliation (`multiverse hpc collect`)**:
   - Queries `sacct` (preserving `--clusters` on multi-cluster sites like VSC `wice`/`genius`) and reconciles scheduler accounting against the container wrapper's own exit file—recording whether Slurm reported `OUT_OF_MEMORY` and flagging exit-code disagreements.
   - Releases reservations and populates `<workdir>/.multiverse/launches/<launch_id>/cohort.json` so `multiverse eval` and `multiverse report` work identically to local runs.

> **Equivalence checks:** `tests/unit/test_local_vs_scheduler_equivalence.py` compares result digests for a deterministic fixture across local, serial, and simulated Slurm execution. `scripts/release/check_slurm_equivalence.sh` runs the check on a real allocation. Matching result digests establish byte-for-byte agreement for the measured outputs.

---

## Zero-Path Container Boundary (Contract v2) & Dual-Digest Provenance

### Contract v2 Mounts (`SPEC-02`, `multiverse/contract/layout.py`)

One pure function (`model_run_layout`) computes mounts and `MVR_*` environment variables for **both** Docker and Apptainer so the two engines cannot disagree:

| Container Path | Mode | Purpose |
|---|---|---|
| `/run/job_spec.json` | `ro` | Resolved job spec: `contract_version`, `model_name`, `model_version`, `hyperparameters`, `replicate_index`, SPEC-01 decimal-string `seeds` table, and `assets` digests. Free of host paths and timestamps. |
| `/input/eval/data.h5mu` | `ro` | Prepared dataset features (`MuData`). Held-out evaluation references are **never** mounted into model containers. |
| `/input/assets/<name>` | `ro` | Optional content-addressed pretrained weights / tokenizers declared in `jobs[].assets`, verified against `sha256:...` before launch. |
| `/output/` | `rw` | Attempt workspace for `/output/embeddings.h5` (HDF5 dataset `latent`), `/output/telemetry.json`, `/output/metrics.json`, `/output/umap.png`, and `/output/run.log`. |
| `/output/checkpoint/` | `rw` | Bound from the attempt's working run directory (excluded from immutable bundles); seeded automatically into `--failed-only` partial re-runs for preemption recovery. |

*(Legacy images declaring `contract_version: 1.x` still run in compatibility mode with `/input/data.h5mu` and `/output/job_spec.json`, stamped as degraded `v1-compat` and refused under `--strict`.)*

### Reproducibility Grades & Claim Boundary (`SPEC-01` & `SPEC-03`)

Every bundle sits at a deterministic job path with a unique immutable directory per attempt:
`<artifacts_root>/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>/`.

`multiverse verify` grades every input noun on a 1–6 scale:

| Grade | Noun Kind | Strict-Admissible? | Typical Source |
|---:|---|:--:|---|
| **6** | `registry_digest` (container) / `content_digest` (dataset or asset) | Yes | Pinned OCI `name@sha256:...`; fingerprinted `.h5mu` dataset or weight blob. |
| **5** | `build_context_hash` | Yes | Content-addressed container build context. |
| **4** | `sif_digest` **with** verified `built_from` → OCI `registry_digest` | Yes | Apptainer SIF materialized via `multiverse model build-sif --from-digest ...` (dual-digest verified at promotion). |
| **3** | `sif_digest` **without** `built_from` | No (Degraded) | SIF built directly from `Singularity.def` or `--set-sif-path` (`--accept-degraded`). |
| **2** | `local_image_id` | No (Degraded) | Local Docker daemon image ID without registry digest. |
| **1** | `unverified_local` / `unresolved_reference` | No (Degraded) | Unverified local tag (`make build-pca`) or unfingerprinted dataset. |

The bundle's **Claim Boundary** is `min(grades)`. A bundle is **strict-acceptable** (publication grade) if and only if all SHA-256 checksums pass, the dual-digest invariant holds, and `claim_boundary >= 4`. Equality comparisons across engines and schedulers use the **Result Digest (`payload_digest`)**—the SHA-256 over sorted `(name, sha256)` artifact entries excluding volatile logs (`run.log`, `container.log`, `orchestrator.log`, `telemetry.json`).

---

## Launch-Scoped Containerized Evaluation

Evaluation never runs inside model containers and **never mutates promoted artifact bundles**. Instead, each launch writes a cohort manifest under `<output_dir>/.multiverse/launches/<launch_id>/cohort.json`, and `multiverse eval` scores all ready members in a dedicated evaluation environment:

```mermaid
flowchart LR
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    COH["cohort.json<br/>Readiness Resolution"]:::truth --> PLAN["MetricPlan Gate<br/>Checks batch_key & label_key<br/>(>= 2 distinct groups)"]:::gate
    BUND[("Promoted Bundles (ro)<br/>embeddings.h5")]:::truth --> EVAL_RT
    DATA[("Registered Datasets (ro)<br/>.obs metadata")]:::truth --> EVAL_RT

    subgraph EVAL_RT["multiverse eval (--backend auto | docker | apptainer | host)"]
        direction TB
        ED["Docker: multiverse-evaluate<br/>(docker-env/evaluation.Dockerfile)"]:::docker
        EA["Apptainer: multiverse-evaluate.sif<br/>(docker-env/evaluation.def, R + kBET)"]:::hpc
        EH["Host Fallback: multiverse[eval]"]:::bio
    end

    PLAN --> EVAL_RT
    EVAL_RT --> MEM["evaluations/{member_id}.json<br/>+ evaluation_report.json<br/>+ plots/dataset_*/scib_results.svg"]:::truth
    MEM --> REP["multiverse report<br/>Replicate mean ± SD · Holm Perm Tests<br/>CSV & LaTeX booktabs"]:::bio
```

- **Backend parity (`--backend auto`)**: Tries Docker first, then Apptainer (building `multiverse-evaluate.sif` from `docker-env/evaluation.def` into `$MULTIVERSE_SIF_DIR` or `<state_root>/sif` on first use, complete with Python `scib-metrics` plus conda-forge R and `kBET`), and finally falls back to `--backend host` if `multiverse[eval]` is installed. Symlinked cluster mounts (such as VSC `/data/leuven/...` → `/vsc-hard-mounts/...`) are automatically bound under both logical and resolved paths.
- **No fabricated labels (`MetricPlan`)**: If `.obs` lacks a valid `cell_type` column (< 2 distinct groups) or `batch` column (< 2 distinct groups), `multiverse/evaluation/metric_plan.py` skips the inapplicable `scIB` family and records `N/A` with an explicit human-readable reason—never inventing random dummy labels.

---

## Annotated Repository Layout

```text
multiverse/
  gui_v2.py                Streamlit GUI v2 (thin views over multiverse.app; Runtime switch Docker | Apptainer)
  cli/                     Canonical CLI tree (manifest, runs, daemon, hpc, catalog, report, verify, bundle, dev)
  cli_entrypoints.py       Unified `multiverse` / `multiverse-cli` dispatcher & maintenance entrypoints
  registration_cli.py      `data register|preprocess`, `model register|build|build-sif|wrap`, `init`
  canonical.py             SPEC-01 reference implementation (RFC 8785 JCS, lexeme decimals, digests, HKDF seeds)
  verify.py                Standalone reviewer verifier (`multiverse verify` — zero kernel/catalog imports)
  sweep.py                 Client/login-node Optuna sweep driver (every trial is a SPEC-01 PlannedJob)
  evaluate.py              In-container grouped scIB benchmark runner (`multiverse-evaluate`)

  app/                     Application service layer (the single home of user-facing behavior)
    compose.py             Single composition root (`build_kernel` for Docker and Apptainer)
    manifest.py            Manifest v2 Pydantic schema (`extra="forbid"`), v1 converter, templates
    manifest_builder.py    GUI/programmatic catalog-to-Manifest-v2 builder
    plan.py                Plan expansion: SPEC-01 job IDs, HKDF seed tables, noun grades, claim boundary
    admission.py           Dry-run broker admission preview (`AdmissionPreview`)
    runs.py / run_cmd.py   RunService, image/SIF pre-flight, resume (`--skip-completed`), `--failed-only`
    daemon.py              Long-lived kernel daemon (`<state_root>/kernel.sock` + `daemon.json` backend lock)
    frozen.py / hpc.py     Resolve-on-submit `freeze()`, `run_local()`, `hpc submit` & `hpc collect`
    sweeps.py              SweepService integration over RunService / HPC frozen jobs
    triage.py              Automated failure classification (contract_violation, resource_kill, infra, model_error)
    evaluation.py          EvaluationService (Docker, Apptainer SIF, and host backends)
    report.py              Statistical tables (mean ± SD, unpaired exact permutation tests + Holm, LaTeX booktabs)
    devkit.py / wrap.py    `multiverse dev [--run]` contract linter & `multiverse model wrap` generator
    services.py            Containerized MLflow & Optuna UI lifecycle (Docker images or Apptainer SIFs)
    gui_api.py             Synchronous facade consumed exclusively by `gui_v2.py`

  contract/                SPEC-02 Container I/O Contract (`layout.py` single mount/env source for v2 & v1-compat)
  catalog/                 Append-only hash-chained `events.jsonl` log, SHA-256 fingerprinting, legacy importer
  mvd/                     Kernel state machine (`kernel.py`) and engine-agnostic `MvdContainerExecutor`
  docker_supervisor/       `ContainerEngine` protocol, `RealDockerEngine`, label leases, `CancelSaga`
  apptainer/               `LocalApptainerEngine`, digest-keyed SIF cache (`images.py`), `probe.py`, `registry.py`, `fake.py`
  scheduler/               `SchedulerAdapter` protocol: `LocalAdapter`, `LocalBatchAdapter`, `SlurmAdapter`
  broker/                  Host RAM/GPU resource broker and journaled reservation ledger
  promotion/               `PromotionSaga`, atomic staging/rename, quarantine preservation
  artifact/                `ArtifactManifest`, `.sha256` sidecars, dual-digest check, `payload_digest`, tar bundle I/O
  journal/                 Append-only kernel journal writer/reader
  index/                   Rebuildable SQLite run index (`kernel/multiverse_state.db`)
  evaluation/              Launch cohorts, readiness gate, `MetricPlan`, container runner, `MemberResult`
  doctor/                  Health probes (Docker, Apptainer enforceability, Slurm & `--deep-slurm`, storage, index drift)
  gc/ & projection/        Workspace/quarantine garbage collector and `mlflow_sync` projection
  worker/                  Lightweight in-container Python SDK (`multiverse[worker]`)

docker-env/                Dockerfiles AND Apptainer `.def` recipes for `evaluation`, `mlflow`, and `optuna`
spec/                      Normative specifications (`SPEC-01` through `SPEC-05`) and `spec01.json` test vectors
store/models/<slug>/       Built-in model packages (`model.yaml`, `hyperparameters.schema.json`, `Dockerfile`, `Singularity.def`, `run.py`)
```
