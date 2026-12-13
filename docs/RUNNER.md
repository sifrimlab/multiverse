# Runner & Orchestration

This guide covers how Multiverse turns a `run_manifest.yaml` into verified, reproducible artifact bundles across **three interchangeable execution paths**:

1. **Workstation Docker** (default local daemon path)
2. **Local Apptainer** (daemonless, Docker-free single-node execution)
3. **HPC Slurm + Apptainer** (frozen-job cluster execution via `multiverse hpc submit` and `multiverse hpc collect`, validated on real Slurm hardware — see `RELEASING.md`)

---

## Command Surface Quick Reference

| Workflow | Command | When to Use |
|---|---|---|
| **Single-shot run (Docker)** | `uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output` | Default workstation benchmark; auto-converts v1 manifests and auto-builds missing local Docker images unless `--no-build`. |
| **Single-shot run (Local Apptainer)** | `uv run multiverse run --backend apptainer --manifest run_manifest.yaml --output store/artifacts/run_output` | Single Linux server or interactive HPC compute node without Docker. Add `--accept-degraded` for `.def`-built SIFs. |
| **Long-lived Daemon + Client** | `uv run multiverse daemon start --backend <docker\|apptainer>` then `uv run multiverse runs submit run_manifest.yaml` | Powers the Streamlit GUI and multi-run workstation sessions; survives browser or terminal disconnects. |
| **HPC Cluster (Slurm + Apptainer)** | `uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run --scheduler slurm ...` then `uv run multiverse hpc collect --workdir /scratch/mvr-run` | Multi-node cluster execution: freezes jobs on the login node, runs one offline `sbatch` allocation per job/trial. |
| **Dry-run Plan Inspection** | `uv run multiverse manifest plan run_manifest.yaml --backend <docker\|apptainer>` | Preview expanded `dataset × model × replicate` matrix, SPEC-01 job IDs, HKDF seeds, noun grades, and claim boundary without running containers. |
| **Simple Self-Contained Profile** | `uv run multiverse run --simple --manifest simple.yaml --output ./bundles` | Catalog-free, inline-manifest execution writing bundles to `<output>/<job-name>/attempt-<id>/`. |
| **Build Apptainer SIF** | `uv run multiverse model build-sif --slug <slug> [--from-digest name@sha256:...]` | Materialize a strict SIF from a pinned OCI digest (`ADR 0002`), or build a degraded SIF from `Singularity.def` (`make build-sif slug=<slug>`). |
| **Evaluate & Report** | `uv run multiverse eval --backend auto --output <dir>` then `uv run multiverse report --output <dir> --latex table.tex` | Score launch cohorts in the evaluation container (Docker or Apptainer SIF) and generate statistical tables. |
| **Verify & Export Bundle** | `uv run multiverse verify <bundle-dir> [--require-strict]` and `uv run multiverse bundle export <bundle-dir> --output run.tar.gz` | Standalone reviewer audit (checksums, dual-digest, claim boundary) and deterministic PAX tar export. |

---

## Three Execution Paths, One Promotion Contract

Regardless of where a container runs, every job passes through the same **Plan → Contract v2 Mount → Semantic Validation → Atomic Promotion Saga** pipeline and produces an identical `payload_digest`:

```mermaid
flowchart LR
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef proj fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,stroke-dasharray: 5 3,color:#111827

    M["run_manifest.yaml<br/>(v2 or auto-converted v1)"]:::control --> P["PlanService<br/>SPEC-01 Job ID · HKDF Seeds<br/>Grades (1-6) · Claim Boundary"]:::control

    P -->|Path A: Docker| DA["RealDockerEngine<br/>Broker Admission · Labels & Leases<br/>--network none · mem_limit · GPU"]:::docker
    P -->|Path B: Local Apptainer| LA["LocalApptainerEngine<br/>Digest SIF Cache · Isolation Probe<br/>Detached setsid Crash-Safe Wrapper"]:::hpc
    P -->|Path C: HPC Slurm| FR["hpc submit -> frozen.json<br/>sbatch -> Compute Node:<br/>run-local + $TMPDIR SIF Checksum"]:::hpc

    DA --> VAL{"Semantic Validation &<br/>Dual-Digest Check"}:::gate
    LA --> VAL
    FR --> VAL

    VAL --> SAGA["PromotionSaga<br/>Atomic Stage & Rename"]:::gate
    SAGA --> BUND[("Immutable Bundle<br/>{job_folder}/attempt-{id12}/<br/>Identical payload_digest")]:::truth
    BUND -.-> IDX[("SQLite Index &<br/>MLflow Projection")]:::proj
```

---

## Path A: Workstation Docker (Default)

Docker is the default backend when neither `--backend` nor `backend:` in the manifest specifies otherwise.

1. **Pre-flight & Auto-build**: Datasets and models are resolved from `catalog/events.jsonl`. Missing local Docker images are built automatically from `model.yaml` unless `--no-build` is passed. Missing `.obs` metadata columns (`batch_key`, `cell_type_key`) surface clear evaluation warnings before any container launches.
2. **Broker Admission**: `ResourceBroker` reserves each job's declared `mem_limit` (from the job or `model.yaml` defaults) and checks opt-in GPU availability (`gpu: true`).
3. **Contract v2 Execution**: `DockerSupervisor` launches the container via `RealDockerEngine` with read-only inputs (`/run/job_spec.json`, `/input/eval/data.h5mu`, `/input/assets/<name>`), writable `/output/` and `/output/checkpoint/`, network disabled, and normalized environment (`TZ=UTC`, `LC_ALL=C.UTF-8`, HKDF `PYTHONHASHSEED`).
4. **Validation & Promotion**: Exit code `0` is never trusted alone—`PromotionSaga` opens `embeddings.h5`, validates `latent` dimensions against the dataset's `n_obs`, records SHA-256 digests into `artifact_manifest.json` + `.sha256`, and atomically renames the staged bundle into `store/artifacts/`.

### Provenance Policy on Docker (`--strict`)

During local iteration (`make build-pca`), images live in the local Docker daemon without a remote OCI registry digest. Docker therefore defaults to **`accept_degraded=True`** so researchers can iterate freely (stamping `unverified_local` / `local_image_id` in the bundle). For publication runs against registry-pushed images, enforce strict provenance with `--strict`:

```bash
uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output --strict
```

---

## Path B: Local Apptainer (Docker-Free Single Host)

Run on any Linux server or interactive cluster node with `apptainer` (or `singularity`) on `PATH`—no root privileges, no Docker daemon, and no batch scheduler required:

```bash
uv run multiverse run --backend apptainer --manifest run_manifest.yaml --output store/artifacts/run_output
```

Key behaviors of `LocalApptainerEngine`:

- **Single OCI Digest Cache (`ADR 0002`)**: Models registered with a pinned OCI digest (`name@sha256:<digest>`) are pulled once into `<state_root>/apptainer/sif/<digest>.sif`. At promotion, Multiverse verifies the **dual-digest invariant**: the runtime SIF's `built_from` must match the planned `image_identity` digest, or the run fails closed. Bare mutable tags without a digest are always refused.
- **Local `.def` SIFs (`--accept-degraded`)**: A model with only a local `.sif` (e.g. built from `Singularity.def`) carries no OCI `built_from` link. Pass `--accept-degraded` for exploratory runs; its bundle is honestly graded `3` (non-strict).
- **Live Isolation Probing**: On first use, `multiverse/apptainer/probe.py` tests whether the host can enforce `--net --network none`, cgroup v2 `--memory`, and `--nv`, and checks setuid vs. rootless mode. `--strict` refuses unenforceable network isolation; degraded runs record exact enforcement booleans under `runtime_environment.enforced` alongside CPU ISA and GPU hardware fingerprints.
- **Crash-Surviving Wrapper**: Each container executes inside a detached `setsid` wrapper that writes its exit code atomically (`tmp` + rename) and registers its process group in `<state_root>/apptainer/runs/<container_id>.json`. If the CLI or daemon restarts mid-run, the kernel reconciles the live or completed container cleanly.

---

## Path C: HPC Cluster — Slurm + Apptainer (Frozen Jobs)

On multi-node HPC clusters, compute nodes typically lack internet access and share parallel filesystems (Lustre / GPFS) where `HOME` quotas are tight and metadata storms hurt performance. Multiverse uses a **Resolve-on-Submit, Execute-from-Frozen** architecture (`multiverse hpc submit` → `multiverse run-local` → `multiverse hpc collect`):

```mermaid
sequenceDiagram
    autonumber
    actor User as Researcher / Ops
    participant Login as Login Node<br/>(multiverse hpc submit)
    participant FS as Shared Scratch<br/>(--workdir & SIF cache)
    participant Slurm as Slurm Controller<br/>(sbatch / sacct)
    participant Node as Compute Node Allocation<br/>(multiverse run-local)

    User->>Login: multiverse hpc submit manifest.yaml --workdir /scratch/run --scheduler slurm
    Login->>FS: Materialize SIF (by OCI digest or catalog SIF) & run Enforceability Probe
    Login->>FS: Derive SPEC-01 job_id + HKDF seeds -> write signed frozen.json
    Login->>FS: Journal reservation in workdir (honors --max-inflight)
    Login->>Slurm: sbatch job script (partition, account, clusters, mem, gpus)
    Slurm-->>Node: Allocate resources & start batch script (offline / air-gapped)
    Node->>FS: Read frozen.json (ZERO tag resolution, pulls, or re-probing)
    opt --stage-dir '$TMPDIR' enabled
        Node->>Node: Copy SIF to node-local $TMPDIR & re-verify frozen sif_sha256
    end
    Node->>Node: Run LocalApptainerEngine (--containall) + PromotionSaga
    Node->>FS: Write immutable bundle + result.json + wrapper exit file
    User->>Login: multiverse hpc collect --workdir /scratch/run
    Login->>Slurm: Query sacct (exit code, MaxRSS, OOM state)
    Login->>FS: Reconcile wrapper exit file vs sacct, release reservations, update cohort.json
    Login-->>User: Per-job status, failure triage & ready launch cohort for multiverse eval
```

### Standard Slurm Workflow

Place datasets, `$MULTIVERSE_SIF_DIR`, `--workdir`, and your environment on a filesystem mounted on all compute nodes (e.g. `$VSC_DATA` / `$VSC_SCRATCH`):

```bash
# 1. Verify Apptainer + Slurm readiness (add --deep-slurm for a 1-second live allocation smoke test)
uv run multiverse doctor --backend slurm

# 2. Freeze jobs and submit to Slurm
uv run multiverse hpc submit run_manifest.yaml \
  --workdir /scratch/mvr-run \
  --scheduler slurm \
  --partition batch \
  --account <project> \
  --time-minutes 120 \
  --mem-gb 32 \
  --cpus-per-task 8 \
  --stage-dir '$TMPDIR'

# 3. Poll / collect completed allocations (safe to run repeatedly)
uv run multiverse hpc collect --workdir /scratch/mvr-run

# 4. Evaluate in the Apptainer evaluation SIF and export tables
uv run multiverse eval --backend apptainer --output /scratch/mvr-run
uv run multiverse report --output /scratch/mvr-run --csv results.csv --latex results.tex
```

### Important HPC Flags & Capabilities

- **Provenance default on HPC**: Because HPC benchmarks normally pull curated images, `hpc submit` defaults to **strict provenance** (`accept_degraded=False`). When running SIFs built locally from `Singularity.def` without an OCI digest, opt in explicitly with `--accept-degraded` (or `accept_degraded: true` in the manifest, or `ACCEPT_DEGRADED=1` with `make run-slurm`).
- **Multi-cluster Slurm sites (`--clusters`)**: On sites where login nodes submit across named clusters (e.g. VSC `--clusters wice` or `--clusters genius`), pass `--clusters <name>`. The cluster name is persisted on each job handle so later `hpc collect`, `sacct`, and `scancel` calls target the right cluster automatically.
- **Per-job resource overrides**: CLI flags (`--partition`, `--account`, `--qos`, `--time-minutes`, `--mem-gb`, `--cpus-per-task`, `--gpus`) act as defaults; top-level `slurm:` and per-job `jobs[].slurm:` blocks in `run_manifest.yaml` override them key-by-key (`extra_directives` supported). Setting `gpu: true` on a job automatically requests at least 1 GPU.
- **Node-local SIF staging (`--stage-dir '$TMPDIR'`)**: Copies the `.sif` once to fast node-local NVMe/RAM scratch and verifies `sif_sha256` against `frozen.json` before launch—avoiding shared-filesystem metadata bottlenecks across large job arrays.
- **Throttling & Sweeps (`--max-inflight`)**: Bounds concurrent active submissions. For jobs with a `sweep:` block, `hpc submit` drives the Optuna study from the submitting host (one frozen Slurm job per trial, releasing each reservation as trials finish; re-running the command against the same `--workdir` resumes the study).
- **Scheduler-free testing (`--scheduler local` | `local-batch`)**: Executes the exact `freeze() -> run-local` pipeline on a single machine without Slurm.
- *(Note: `multiverse run --backend slurm` and the retired `slurm-submit` subcommand were removed in `0.3.0` and print a pointer to `multiverse hpc submit`.)*

---

## Daemon Mode, Run Lifecycle, Failure Triage & Tombstone (`hide`)

For interactive workstation use and the Streamlit GUI, start a long-lived kernel daemon bound to `<state_root>/kernel.sock`. One daemon serves one backend (`docker` or `apptainer`, recorded in `daemon.json`) and refuses plans targeting the other:

```bash
uv run multiverse daemon start --backend docker
uv run multiverse daemon status

uv run multiverse runs submit run_manifest.yaml --skip-completed
uv run multiverse runs list
uv run multiverse runs show <attempt-id>
uv run multiverse runs cancel <attempt-id>
uv run multiverse runs hide <attempt-id> --reason "corrupted preprocessing upstream"
```

### Run State Machine & Tombstone Semantics

```mermaid
stateDiagram-v2
    [*] --> PENDING: submit_run
    PENDING --> ADMITTED: ResourceBroker grants RAM/GPU lease
    ADMITTED --> RUNNING: ContainerEngine.launch()
    RUNNING --> EVALUATING: Exit code 0 (post-run checks)
    EVALUATING --> PROMOTING: Outputs & dual-digest valid
    PROMOTING --> ARTIFACT_SUCCESS: PromotionSaga atomic rename

    PENDING --> CANCELLED: runs cancel
    ADMITTED --> CANCELLED: runs cancel
    RUNNING --> CANCELLED: CancelSaga (SIGTERM -> SIGKILL)

    ADMITTED --> FAILED: Refused (strict guard / probe)
    RUNNING --> FAILED: Non-zero exit / OOM / lost wrapper
    EVALUATING --> FAILED: Contract violation / dual-digest mismatch
    PROMOTING --> RECOVERY_PENDING: Interrupted promotion (quarantined)

    ARTIFACT_SUCCESS --> HIDDEN_TOMBSTONE: runs hide (tombstone_run)
    FAILED --> HIDDEN_TOMBSTONE: runs hide (tombstone_run)
```

- **Automated Failure Triage**: Every `FAILED` run is automatically classified into one of five actionable categories—`contract_violation` (missing `embeddings.h5`, wrong `n_obs`), `resource_kill` (OOM from cgroups or Slurm `sacct`), `infrastructure` (engine/scheduler fault), `model_error` (Python traceback in `container.log`), or `refused` (strict provenance or enforceability refusal)—with tailored remediation advice and log tails in `runs show`, `multiverse run`, and the GUI.
- **Resuming (`--skip-completed`) & Partial Re-runs (`--failed-only`)**:
  - Planning never silently drops requested jobs. Passing `--skip-completed` (or `skip_completed: true`) skips only jobs whose canonical **SPEC-01 `job_id`** already has a non-hidden `ARTIFACT_SUCCESS` bundle on disk.
  - Passing `--failed-only` to `multiverse run` re-runs only jobs whose prior attempts all failed, seeding `/output/checkpoint/` from the last attempt's checkpoint folder.
- **Durable Hide (`multiverse runs hide`)**: Hiding a run appends a `TOMBSTONE` event to the kernel journal (surviving `maintain rebuild-index` without deleting files on disk). Semantics (`ADR 0004 Q4`): *"not acceptable as my result"*—hidden runs disappear from default listings (`runs list --all` shows them), and `--skip-completed` deliberately **re-runs** hidden jobs so a known-bad run can be hidden and cleanly replaced.

---

## Building Apptainer SIF Files

Multiverse supports two ways to materialize `.sif` images, corresponding to strict publication provenance vs. fast local definition builds:

### 1. Canonical Strict Path: Derive from a Pinned OCI Digest (`ADR 0002`)

Pulling a SIF from an immutable OCI manifest digest records `built_from = sha256:<digest>` in the catalog (`sif_materialized`), achieving **Grade 4 (strict-admissible)** provenance that is provably identical to Docker runs of the same digest:

```bash
uv run multiverse model build-sif --slug pca --from-digest ghcr.io/lab/multiverse-pca@sha256:<64-hex>
```

### 2. Docker-Free Definition or Local Daemon Builds (Degraded Provenance)

When developing directly on a cluster without pushing to a container registry, build from each model's bundled `Singularity.def` (or convert from a local Docker daemon):

```bash
# Build one built-in model from store/models/<slug>/container/Singularity.def
make build-sif slug=pca SIF_OUTPUT_DIR=/scratch/sifs

# Build all 7 built-in models
make build-sifs SIF_OUTPUT_DIR=/scratch/sifs

# Or via the CLI directly (methods: def-file | docker-daemon)
uv run multiverse model build-sif --slug pca --method def-file --output-dir /scratch/sifs --force
```

> **Storage tip for HPC quotas:** The seven built-in scientific SIFs occupy ~15–20 GB combined. Set `MULTIVERSE_SIF_DIR=/scratch/<project>/sifs` (and optionally `APPTAINER_CACHEDIR` / `APPTAINER_TMPDIR` on scratch or node-local `$TMPDIR`) before building or launching `make gui` so `$HOME` or small `$VSC_DATA` quotas never fill up.

---

## Containerized Evaluation, Statistical Reports & Reviewer Verification

### Containerized Evaluation (`multiverse eval`)

`multiverse eval` never requires installing heavy single-cell Python/R stacks on the host when Docker or Apptainer is available:

```bash
# Auto-selects Docker -> Apptainer SIF (builds docker-env/evaluation.def on first use) -> host fallback
uv run multiverse eval --backend auto --cohort store/artifacts/run_output/.multiverse/launches/<launch_id>/cohort.json

# Explicit Apptainer evaluation (typical on HPC clusters; evaluates latest launch in --output)
uv run multiverse eval --backend apptainer --output /scratch/mvr-run
```

### Statistical Reporting (`multiverse report`)

Generates comparative benchmark tables from a launch's `scIB` evaluation results:

```bash
uv run multiverse report --output store/artifacts/run_output --csv benchmark.csv --latex benchmark.tex
```

- Groups multi-seed replicates (`replicates: N`) into `mean ± SD`; stamps single-seed runs explicitly with `"n=1: no uncertainty estimate"`.
- Refuses to mix runs evaluated against different dataset bytes in the same comparison table.
- Computes pairwise **exact unpaired permutation tests** across replicate scores with **Holm family-wise error correction**, distinguishing statistically supported differences from noise.

### Standalone Reviewer Verification & Export (`multiverse verify`, `multiverse bundle`)

Reviewers or collaborators can audit and exchange bundles without starting a daemon or touching a catalog:

```bash
uv run multiverse verify <bundle-dir> --require-strict
uv run multiverse bundle export <bundle-dir> --output pbmc_multivi_attempt.tar.gz
uv run multiverse bundle import pbmc_multivi_attempt.tar.gz --to ./imported_bundles
```

---

## Simple Profile (`--simple`) and Manifest v2 Conversion

- **Convert & preview legacy manifests**:
  ```bash
  uv run multiverse manifest template --task embedding
  uv run multiverse manifest convert run_manifest.yaml --output run_manifest.v2.yaml
  uv run multiverse manifest plan run_manifest.v2.yaml
  ```
- **Catalog-free inline runs (`--simple`)**: Executes in-process without a catalog or daemon, writing bundles to `<output>/<job-name>/attempt-<id>/`:
  ```bash
  uv run multiverse run --simple --manifest simple_manifest.yaml --output ./bundle-output
  ```

---

## Maintenance & Upgrades

### Diagnostics (`multiverse doctor`)

```bash
uv run multiverse doctor
uv run multiverse doctor --backend apptainer
uv run multiverse doctor --backend slurm
uv run multiverse doctor --deep-slurm --slurm-smoke-partition batch
uv run multiverse doctor --json
```

### Rebuilding the SQLite Index (`multiverse maintain rebuild-index`)

```bash
uv run multiverse maintain rebuild-index --state-root <state-root> --verify
uv run multiverse maintain rebuild-index --state-root <state-root> --store-root <state-root>/store
```

### Garbage Collection (`multiverse maintain gc`)

Cleans expired failed workspaces, cancelled runs, and quarantine directories (dry-run by default; promoted artifacts are never touched unless `--apply-to-promoted` is explicitly requested and an `EXPORTED` marker is present or `--no-export-required` is set):

```bash
uv run multiverse maintain gc --dry-run
uv run multiverse maintain gc --apply --retention-failed 86400 --retention-cancelled 3600
```

### Offline MLflow Backfill (`multiverse maintain mlflow-sync`)

```bash
uv run multiverse maintain mlflow-sync --bundle <bundle-dir> --tracking-uri sqlite:////scratch/mlflow.db
```

### Migrating Pre-0.3.0 State (`multiverse migrate`)

Imports legacy `asset_registry.db` and `multiverse_state.db` datasets, models, and historical runs (stamped honestly as `LEGACY_IMPORT` journal records) into `catalog/events.jsonl` and the kernel journal:

```bash
uv run multiverse migrate --dry-run
uv run multiverse migrate
```

---

## Troubleshooting

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `refused` / `unverified_local` on Docker | Passed `--strict` with a locally built image lacking an OCI registry digest. | Omit `--strict` during development, or push/pull the image by digest. |
| `no Apptainer SIF and no pinned image digest` | Apptainer refuses mutable tags (`ADR 0002`), and no SIF is registered for the model. | Build or pull a SIF with `uv run multiverse model build-sif --slug <slug>` (or GUI **Catalog → Build Apptainer SIFs**). |
| Strict refusal on Apptainer / `hpc submit` | SIF was built from `Singularity.def` (Grade 3, no `built_from`) or host lacks rootless `--net` isolation. | Use `--from-digest` for publication runs, or pass `--accept-degraded` to opt into stamped degraded provenance. |
| `"The daemon serves docker, not apptainer"` | A running daemon locks its backend in `daemon.json`. | Stop the existing daemon from the GUI sidebar (or start a separate `--state-root`) and run `uv run multiverse daemon start --backend apptainer`. |
| Catalog looks empty after upgrading to `0.3.0` | Legacy SQLite registries are no longer read automatically. | Run `uv run multiverse migrate` once (idempotent). |
| Run ends in `FAILED` | Model traceback, OOM kill, or missing `embeddings.h5`. | Run `uv run multiverse runs show <attempt>` (or inspect GUI triage panel) plus `orchestrator.log` and `container.log` under `store/workspaces/<attempt>/`. |
| SQLite listings look stale | Interrupted projection or deleted DB file. | Run `uv run multiverse maintain rebuild-index --state-root <root>`. |
