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

Choose the launch command based on where the model will run. Docker and local Apptainer launch on the current host. `hpc submit` prepares jobs for Slurm, and the compute allocation runs Apptainer.

| If you have | Launch with | What to look for |
|---|---|---|
| A host with Docker Engine | `multiverse run --backend docker` | The promoted bundle path in the run output |
| A Linux host or interactive node with Apptainer | `multiverse run --backend apptainer` | The promoted bundle path in the run output |
| A Slurm cluster with Apptainer and shared storage | `multiverse hpc submit` | Slurm job IDs, then bundle paths from `multiverse hpc collect` |

```mermaid
flowchart TD
    accTitle: Shared promotion across Docker, Apptainer and Slurm
    accDescr: The benchmark plan can run through Docker, Apptainer on this host, or Apptainer inside a Slurm allocation. All three paths validate outputs before promoting a bundle.

    PLAN["Resolve benchmark plan"] --> D["Docker"]
    PLAN --> A["Local Apptainer"]
    PLAN --> S["Freeze job → Slurm → Apptainer"]
    D --> V["Validate outputs and image provenance"]
    A --> V
    S --> V
    V --> B["Promote bundle"]
```

All three paths use the same container I/O contract and promotion checks. Use `multiverse verify` to compare `payload_digest` values across successful bundles. Equal digests indicate that the result-bearing artifacts match byte for byte.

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

Slurm queues jobs and starts an allocation when resources are available. Multiverse prepares the inputs at submission so the allocation can run using shared files. The three commands are `hpc submit`, `run-local`, and `hpc collect`.

```mermaid
sequenceDiagram
    accTitle: How a Multiverse job moves through Slurm
    accDescr: The submitting host resolves inputs and writes the frozen job to shared storage. A Slurm allocation runs the frozen job with Apptainer and writes results back. Collection uses both Slurm accounting and the saved results.

    participant Submit as Submitting host
    participant Shared as Shared storage
    participant Slurm
    participant Compute as Compute allocation

    Submit->>Shared: Resolve inputs and SIF, then write frozen.json
    Submit->>Slurm: Submit batch script (sbatch)
    Slurm->>Compute: Start allocation
    Compute->>Shared: Read frozen job, dataset and SIF
    Note over Compute: Optionally stage SIF to node-local scratch
    Compute->>Compute: Verify SIF checksum and run Apptainer
    Compute->>Shared: Save result.json and any promoted bundle
    Submit->>Slurm: Collect job state and exit code (sacct)
    Submit->>Shared: Reconcile results and update launch cohort
```

The submitting host resolves job IDs and seeds, verifies asset digests, materializes images, and probes isolation. The allocation uses the saved inputs and probe results. It can execute without registry access when the dataset, assets, SIF, software environment, and workdir are available on shared storage. `frozen.json` includes a `frozen_digest` checksum. The batch wrapper writes a separate exit-code file for reconciliation with Slurm accounting.

### Standard Slurm Workflow

Use a filesystem mounted at the same path on the submitting host and all compute nodes for datasets, assets, SIFs, the Python environment, and `--workdir`. Pinned OCI pulls cache SIFs under `<state_root>/apptainer/sif/`. Replace `batch`, `my_project`, and the workdir with values for your site. If your site provides `singularity` as the executable, pass `--apptainer singularity` to `hpc submit`.

```bash
# 1. Verify Apptainer + Slurm readiness (add --deep-slurm for a 1-second live allocation smoke test)
uv run multiverse doctor --backend slurm

# 2. Freeze jobs and submit to Slurm
uv run multiverse hpc submit run_manifest.yaml \
  --workdir /scratch/mvr-run \
  --scheduler slurm \
  --partition batch \
  --account my_project \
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

Pulling a SIF from an immutable OCI manifest digest records `built_from = sha256:<digest>` in the catalog (`sif_materialized`), giving the Apptainer runtime image **Grade 4** provenance. Docker can use the same OCI source digest. Set `PCA_OCI_REF` to your full registry reference in `name@sha256:…` form before running:

```bash
uv run multiverse model build-sif --slug pca --from-digest "$PCA_OCI_REF"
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

> **Storage for SIFs:** `MULTIVERSE_SIF_DIR` controls the default destination for definition-file and Docker-daemon builds, evaluation images, and service images. OCI-derived model SIFs use `<state_root>/apptainer/sif/`. For Slurm, choose a shared filesystem with room for both image directories and the workdir.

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
