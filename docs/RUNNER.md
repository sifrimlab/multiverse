# Runner & Orchestration

> **Slurm:** `multiverse hpc submit` passed the local-vs-Slurm equivalence
> check on a real cluster (VSC wICE, `RELEASING.md`), so it no longer needs
> `--experimental` (the flag is accepted and ignored). Docker is the default
> backend.

This page documents the current execution path for turning `run_manifest.yaml` into validated artifact bundles.

## Entry Points

| Surface | Command | Notes |
|---|---|---|
| Canonical CLI (Docker) | `multiverse run --backend docker --manifest <path> --output <dir>` | Docker is the fallback when no backend is declared. |
| Canonical CLI (Slurm) | `multiverse hpc submit <manifest> --workdir <shared dir> --scheduler slurm` | Freezes each job on this host, submits one `sbatch` per job; `multiverse hpc collect --workdir <dir>` reports results. |
| Simple profile (no daemon) | `multiverse run --simple --manifest <simple_manifest.yaml> --output <dir>` | Kernel path in-process; bundles at `<dir>/<job-name>/`. See [Simple Profile](#simple-profile---simple). |
| Build SIF | `multiverse model build-sif --slug <slug> --output-dir <dir>` | Build an Apptainer SIF from a model's Dockerfile or Singularity.def. See [Building SIF Files](#building-sif-files). |
| Source checkout | `uv run multiverse run --backend <docker\|apptainer> --manifest <path> --output <dir>` | Run without installing globally. |
| GUI | Streamlit **Plan & Run** view | Submits to the kernel daemon (`multiverse daemon start`); see [GUI.md](GUI.md). |
| Maintenance | `multiverse doctor`, `multiverse maintain rebuild-index`, `multiverse maintain gc --dry-run`, `multiverse maintain mlflow-sync`, `multiverse migrate`, `multiverse migrate-state-dir` | Recovery and projection commands. Use `uv run multiverse ...` from a source checkout. |

## Execution Pipelines

### Docker (default)

```mermaid
flowchart LR
    A[run_manifest.yaml] --> B[Parse and validate]
    B --> C[mvd kernel]
    C --> D[Resource broker]
    D --> E[Docker supervisor]
    E --> F[Model container]
    F --> G[Semantic validation]
    G --> H[Promotion saga]
    H --> I[Artifact bundle]
    I --> J[SQLite rebuildable index]
    I --> K[MLflow projection]
```

1. **Parse and validate.** The manifest is checked against the local registry before any run is submitted.
2. **Submit to mvd.** The CLI and GUI submit jobs through the kernel/client boundary. The kernel owns state transitions, cancellation, and execution tasks.
3. **Launch Docker through the supervisor.** The supervisor labels containers, records launch intent in the journal, and polls through the `RealDockerEngine` adapter.
4. **Write the model contract.** Each workspace receives `job_spec.json`; the container sees `/input/data.h5mu`, `/output/job_spec.json`, and `/output/`.
5. **Validate outputs.** Successful container exit is not enough. Required artifacts are opened and checked before promotion.
6. **Promote through a saga.** The workspace is staged under an owned staging directory and atomically renamed into the artifact store only after validation.
7. **Project to MLflow.** MLflow is a projection. A valid artifact bundle can be scientifically successful even if tracking sync is pending or failed.

### Slurm + Apptainer

On HPC clusters, jobs are **frozen** on the submitting host (dataset, SIF
digest, enforcement probe and options resolved once) and each frozen job runs
in its own allocation through `multiverse run-local`. Put the manifest's data,
the SIF, the work directory and the virtualenv on a filesystem every compute
node sees (e.g. `$VSC_DATA` / `$VSC_SCRATCH`), not `$HOME`-only paths.

```bash
uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run \
  --scheduler slurm \
  --partition batch --account <project> --time-minutes 60 --mem-gb 16
uv run multiverse hpc collect --workdir /scratch/mvr-run
```

- Multi-cluster sites (e.g. VSC: `genius`, `wice`) need `--clusters <name>`;
  `sacct`/`scancel` then use the same cluster, also from a later `collect`.
- Resources: the CLI flags are defaults; the manifest's `slurm:` block (global,
  then per job) overrides them key by key (`partition`, `account`, `qos`,
  `clusters`, `time_minutes`, `mem_gb`, `cpus_per_task`, `gpus`,
  `extra_directives`), and `gpu: true` asks for at least one GPU.
- v1 manifests are converted in memory, as for `multiverse run`.
- `--stage-dir '$TMPDIR'` copies the SIF to node-local scratch; the checksum is
  re-verified after the copy.
- `--max-inflight` bounds jobs submitted and not yet collected; reservations
  are journaled in the work directory before `sbatch`.
- Sweeps: a manifest job with a `sweep:` block is driven from the submitting
  host (the command blocks; one Slurm job per trial; re-run the same command
  to resume). Keep the driver on one host when the work directory is on NFS.

Each bundle records the Apptainer runtime facts (version, setuid vs
user-namespace mode, which limits were enforced). `multiverse run --backend
slurm` is refused with a pointer to `hpc submit`.

## Run States

| State | Meaning |
|---|---|
| `PENDING` / `ADMITTED` | The kernel accepted the run and is preparing execution. |
| `RUNNING` | The model container is active. |
| `TRAINING_SUCCEEDED` / `EVALUATING` | The container exited zero and post-run checks are in progress. |
| `PROMOTING` | Validated outputs are being promoted into the artifact store. |
| `ARTIFACT_SUCCESS` | The promoted bundle is the durable scientific result. |
| `FAILED` | Execution failed before a valid artifact was promoted. |
| `CANCELLED` | The user cancelled the run; workspace evidence is preserved. |
| `RECOVERY_PENDING` | The run needs explicit user/operator recovery or adoption. |

## Resuming Completed Work (`skip_completed`)

Launching a manifest runs **every** job in it by default. Planning is a pure
manifest → plan expansion: it never decides that prior work makes a job
unnecessary. This is deliberate — a manifest you explicitly launched should run
what it says, and a stale row in an old table must never make a requested job
silently vanish.

Skipping already-finished work is **opt-in** and **mvd-backed**:

| Surface | How to enable |
|---|---|
| CLI | `multiverse run --manifest <path> --output <dir> --skip-completed` |
| Manifest | `globals.skip_completed: true` |
| GUI | **Run** tab -> *Skip completed jobs (resume)* checkbox; defaults from `globals.skip_completed` when present, otherwise off |

Precedence is: CLI flag / explicit GUI user choice -> `globals.skip_completed`
-> default `false`. In the GUI, an untouched checkbox honors the manifest
global; changing it in the Run tab is an explicit launch override. This keeps
old manifests from skipping jobs unexpectedly while still letting you resume a
large interrupted benchmark.

When enabled, a job is skipped only when its **canonical logical run** already
reached `ARTIFACT_SUCCESS` in the mvd state for the selected `--output`
directory (read from the rebuildable index, falling back to the journal). A
skipped job is never removed from the plan: it is shown — in the CLI preflight
summary and the GUI event log — with the completing attempt id and artifact
directory.

The logical run identity folds in everything that changes the scientific result
or execution recipe: manifest hash, dataset fingerprint, image identity, params
hash, contract version, **seed, preprocessing, and model version**. Editing any
of these produces a new logical run, so it is planned and runnable again even
with `skip_completed` on.

### mvd `ARTIFACT_SUCCESS` vs legacy `SUCCESS`

mvd completion state is `ARTIFACT_SUCCESS`, recorded in the journal and projected
into the rebuildable SQLite index. The legacy `runs` table's `status = 'SUCCESS'`
is **not** authoritative for mvd-backed execution and is never consulted when
planning or resuming a manifest. The legacy table is left intact for old
installations and tooling, but it can neither suppress a manifest job nor mark
one as resumable. Only `ARTIFACT_SUCCESS` with an artifact directory still on
disk counts as completed; `FAILED`, `CANCELLED`, and `RECOVERY_PENDING` never
skip a job.

## Artifact Contract

Every successful run must contain a verified `artifact_manifest.json` and `artifact_manifest.sha256`. The manifest records logical and physical run IDs, dataset fingerprint, image identity, parameter hash, timestamps, owner token, and validated artifact entries with checksums.

SQLite is an index over this state, not the scientific source of truth. If the SQLite file is lost, `multiverse maintain rebuild-index` reconstructs run visibility from the journal and artifact store. For the default tutorial output directory, use:

```bash
uv run multiverse maintain rebuild-index \
  --state-root store/artifacts/run_output \
  --store-root store/artifacts/run_output/store
```

## Required Outputs

| Artifact | Description |
|---|---|
| `artifact_manifest.json` + `.sha256` | Verified bundle metadata and checksum sidecar. |
| `job_spec.json` | Exact runtime instruction passed to the model container. |
| `embeddings.h5` | Required latent matrix at HDF5 dataset `latent`. |
| `metrics.json` | Optional model diagnostics and metric summaries. |
| `umap.png` | Optional visualization. |
| `run.log` | Model SDK log written inside the container by `multiverse.worker`. |
| `container.log` | Host-captured container stdout/stderr; present even when the container crashed before writing `run.log`. |
| `orchestrator.log` | Host-side per-run log: admission, launch, exit classification, promotion outcome, and failure reason. |

Logs for a run that fails before promotion remain in its workspace at `<state-root>/store/workspaces/<attempt-id>/`. Set `MULTIVERSE_LOG_LEVEL=DEBUG` to raise verbosity across the host logs and the in-container `run.log`.

The full I/O contract is documented in [Model Container Contract](MODEL_CONTAINER_CONTRACT.md).

## Image Identity and Publication Mode

The two execution backends have different defaults because their typical workflows differ.

### Docker (local development)

Locally-built images — `make build-pca`, `docker build ...` — have no OCI registry digest. This is the normal workflow for researchers. The Docker executor accepts these images by default and records their identity as `unverified_local` in the artifact manifest.

For a publication-quality run where you want the manifest to prove exactly which registry-published image ran, pass `--strict`:

```bash
uv run multiverse run --manifest run_manifest.yaml --output store/artifacts/run_output --strict
```

`--strict` rejects any image that cannot be traced to a registry digest. Use this only when you have pushed and pulled your model images from a registry.

### Slurm + Apptainer

On HPC, the expectation is reversed: you typically pull a known image from a registry and convert it to a SIF, so `hpc submit` requires a verifiable source by default.

To run with a SIF that has no known registry provenance (e.g. a SIF built from a `.def` file), pass `--accept-degraded` or set `accept_degraded: true` in the manifest:

```bash
uv run multiverse hpc submit run_manifest.yaml --workdir /scratch/mvr-run \
  --scheduler slurm --accept-degraded
```

## Simple Profile (`--simple`)

`--simple` runs the same kernel path in-process (no daemon needed) and writes
each bundle to `<output>/<job-name>/attempt-<id>/` — the layout of the former
simple-mode runner, which was removed in 0.3.0 (its frozen output is pinned in
`tests/fixtures/golden/simple_demo_pca/`). It is useful for scripted one-off
runs and for testing a model image against the artifact contract.

```bash
multiverse run --simple --manifest simple_manifest.yaml --output ./bundle-output
```

A simple-format manifest is self-contained — every value (image, dataset path,
`n_obs`) is in the manifest — and is converted to v2 in memory:

```yaml
schema_version: "1"
jobs:
  - name: "demo_pca"
    model:
      slug: "pca"
      version: "1.0.0"
      image: "multiverse-pca:1.0.0"
      image_digest: "sha256:..."   # optional; promotes identity kind
    dataset:
      slug: "demo"
      path: "/abs/path/to/processed.h5mu"
      n_obs: 100
    params:
      n_components: 20
```

| Flag | Meaning |
|---|---|
| `--strict` | Publication mode: refuse images with no registry provenance. |
| `--validators basic\|strict\|developer` | Override validation level (default: `basic`). |
| `--seed <int>` | Overrides the manifest's seed. |

The kernel path never pulls images (missing ones are built from `model.yaml`
unless `--no-build`), so the old `--no-image-pull` flag has no counterpart.

## Manifest v2 and the Daemon (preview)

`multiverse run` now runs on the new application layer for v1 and v2
manifests and for manifest-less runs (every compatible dataset × model in the
catalog, skipping pairs that already succeeded). A v1 manifest is converted in
memory and every conversion note is printed. Missing local Docker images are
built from the model's `model.yaml` unless `--no-build` is given, and datasets
whose batch / cell-type keys are missing from `obs` are reported up front.
Sweeps run as Optuna studies whose trials are ordinary identified jobs;
`--simple` writes bundles to `<output>/<job-name>/`.

The previous runner was removed in 0.3.0 after `multiverse hpc` passed the
Slurm equivalence check (ADR 0004 Q7): `--old-runner` is refused, and Slurm
manifests (`--backend slurm` or `globals.backend: slurm`) are refused with a
pointer to `multiverse hpc submit`.

```bash
uv run multiverse migrate --dry-run          # import legacy registries into the catalog log
uv run multiverse migrate
uv run multiverse manifest convert run_manifest.yaml -o run_manifest.v2.yaml
uv run multiverse manifest plan run_manifest.v2.yaml   # job ids, seeds, grades, claim boundary
uv run multiverse daemon start                # long-lived kernel; keep this terminal open
uv run multiverse runs submit run_manifest.v2.yaml [--strict] [--skip-completed]
uv run multiverse runs list [--all]
uv run multiverse runs hide <attempt>         # "not acceptable as my result"; journaled
```

**Hiding a run** marks its result as *not acceptable as my result*: it leaves the
listings (the bundle stays on disk; `gc` owns removal), and `--skip-completed`
re-runs exactly that job — the hide-then-resume workflow for a run that succeeded
but is known bad. Resume says how many jobs it re-runs for that reason.

Manifest v2 (`schema_version: 2`) writes decimals as strings
(`learning_rate: "0.001"`), declares `replicates: N` explicitly, and names
`global_seed`; each job's seeds derive from it per SPEC-01. `manifest convert`
rewrites legacy manifests and prints a note for every behaviour-relevant change.

## Scheduled Runs from Frozen Jobs

The scheduler path never re-resolves anything inside an allocation. On the
login node, `multiverse hpc submit` resolves every job once — SIF pulled by OCI
digest, isolation probed, seeds derived — into `<workdir>/<job>/frozen.json`,
then submits a batch script that runs the same reference path a local run uses:

```bash
uv run multiverse hpc submit run_manifest.v2.yaml --workdir /shared/mvr-work \
  --scheduler slurm --partition cpu --mem-gb 32 --time-minutes 120 \
  --stage-dir '$TMPDIR'
uv run multiverse hpc collect --workdir /shared/mvr-work
```

Inside the allocation, `multiverse run-local frozen.json` stages the SIF to
node-local scratch, refuses it if its checksum differs from the frozen one, and
runs it under Apptainer. `hpc collect` reports each job's state and flags any
disagreement between the job's own exit file and Slurm accounting.
`--scheduler local` / `local-batch` run the identical path on this machine;
CI asserts that local and scheduled runs of one frozen job produce the same
payload digest.

## Local Apptainer Backend (opt-in)

`multiverse run --backend apptainer --manifest M --output DIR` (or
`globals.backend: apptainer`) runs each job under bare local Apptainer on this
host — no Docker daemon, no scheduler. Docker remains the default.

- **Images come from one OCI digest** (ADR 0002). A model registered with an
  image digest runs `docker://<repository>@sha256:<digest>`, pulled once into
  `<state>/apptainer/sif/<digest>.sif`. The bundle's `runtime_image_identity`
  is a `sif_digest` whose `built_from` is the digest that was actually pulled;
  if it differs from the manifest's `image_identity`, the run **fails**.
- A model with only a `sif_path` (e.g. built from a `Singularity.def`) runs
  degraded: it needs `--accept-degraded` and its bundle is not strict-acceptable.
  Tags without a digest are refused.
- **Isolation is probed, not assumed.** On first launch the engine checks whether
  this installation can enforce `--network none`, `--memory` and `--nv`. Strict
  mode refuses to run without network isolation; degraded mode runs and records
  what was *not* enforced under `runtime_environment.enforced` in
  `artifact_manifest.json`, next to the host fingerprint (CPU ISA level, GPU
  model/driver/CUDA, thread settings).
- Containers always run with `--containall --cleanenv`; the executor is the only
  source of container environment, including `TZ=UTC`, `LC_ALL=C.UTF-8` and a
  seed-derived `PYTHONHASHSEED`.
- Runs survive the orchestrator: a detached wrapper owns the exit code, and the
  run registry under `<state>/apptainer/runs/` lets a restarted kernel recover it.

## Building SIF Files

**Derive SIFs from the pinned image (ADR 0002).** When the model's OCI digest is
known — `--from-digest <name>@sha256:<digest>` or the digest recorded in the
catalog — `multiverse model build-sif` pulls the SIF from that digest into the
content-addressed cache and records it with derivation evidence (`built_from`),
so Apptainer runs are strict-acceptable and comparable with Docker runs of the
same image:

```bash
uv run multiverse model build-sif --slug pca --from-digest ghcr.io/lab/pca@sha256:<digest>
```

The definition-file and Docker-daemon methods below still work, but their SIFs
carry no derivation evidence: they run degraded and strict mode refuses them.

`multiverse model build-sif` converts a model's Dockerfile or Singularity.def into an Apptainer SIF file and records it in the catalog. Requires `apptainer` (or `singularity`) on `PATH`.

```bash
# From a Singularity.def (default for built-in models; no Docker daemon)
make build-sif slug=pca SIF_OUTPUT_DIR=/scratch/sif

# Build all built-ins from definition files
make build-sifs SIF_OUTPUT_DIR=/scratch/sif

# Explicitly convert an image from a local Docker daemon
multiverse model build-sif --slug pca --method docker-daemon --output-dir /scratch/sif/

# Force-overwrite an existing SIF
multiverse model build-sif --slug pca --output-dir /scratch/sif/ --force
```

The output file is named `<slug>-<version>.sif` and placed in `<output-dir>` (default: `<state-root>/sif/`). After a successful build, the SIF is recorded in the catalog so runs can resolve it. A manifest job can also name a SIF directly with `model.sif_path`.

| Flag | Meaning |
|---|---|
| `--slug <slug>` | Model slug (required). |
| `--output-dir <dir>` | Directory to write the `.sif` file (default: `<state-root>/sif/`). |
| `--method docker-daemon\|def-file` | Build method; auto-detected from `model.yaml` if omitted. |
| `--force` | Overwrite an existing `.sif` file. |
| `--manifest <path>` | Override slug-based manifest lookup with an explicit `model.yaml` path. |

Auto-detection honors `apptainer.build_from`, then prefers
`apptainer.def_file`, and only falls back to `docker-daemon`. A definition may
say `Bootstrap: docker`; that instructs Apptainer to fetch an OCI base itself
and does not require a Docker daemon.

## Evaluation Without Docker

`multiverse eval` runs the evaluation container: the Docker image when the
daemon answers, otherwise the same stack as an Apptainer SIF
(`multiverse-evaluate.sif` in `$MULTIVERSE_SIF_DIR` or `<state root>/sif`,
built from `docker-env/evaluation.def` on first use; `--image` takes another
`.sif`). Both bind the cohort's datasets and bundles at their own paths:

```bash
uv run multiverse eval --backend auto --cohort <launch-dir>/cohort.json
```

Use `--backend docker` or `--backend apptainer` to make the choice explicit.
`--backend host` (the fallback when neither runtime exists) evaluates in this
Python environment and needs the `multiverse[eval]` extra (`make setup`).

## Registry Migration

Since 0.3.0 the catalog event log (`<state root>/catalog/events.jsonl`) is the
only dataset/model registry. Registries written by earlier versions
(`asset_registry.db` and `multiverse_state.db` at the state root) are never read;
import them once:

```bash
uv run multiverse migrate --dry-run   # what would be imported, and every conflict
uv run multiverse migrate
```

The import is idempotent; on conflict `asset_registry.db` wins and the conflict is
printed. Legacy runs are imported as `legacy_import` journal records.
`multiverse migrate-asset-registry` was removed; it prints this pointer.

## Maintenance Command Reference

### `multiverse doctor`

Probes state paths, container engines, storage, workspaces, the reservation ledger, and MLflow projection consistency.

```bash
multiverse doctor
multiverse doctor --json                          # machine-readable output
multiverse doctor --backend slurm                 # require Slurm + Apptainer readiness
multiverse doctor --deep-slurm                    # submit a smoke job to verify Slurm end-to-end
multiverse doctor --deep-slurm --slurm-smoke-partition gpu   # specify partition for smoke job
multiverse doctor --repair-health-probes          # sweep expired entries from health-probe namespaces
```

`--deep-slurm` enumerates partitions via `sinfo` and submits a one-second `--wrap=true` smoke job. It briefly allocates a node, so only use it when you want to confirm Slurm is fully operational (not just installed).

### `multiverse maintain rebuild-index`

Reconstructs `multiverse_state.db` from the append-only journal and artifact store.

```bash
multiverse maintain rebuild-index --state-root <path> --store-root <path>
multiverse maintain rebuild-index --state-root <path> --verify   # read-only drift check; exits 0 if in sync
```

`--verify` reports drift between the journal and the current SQLite projection without writing anything. Exit code 0 = in sync, 1 = drift detected.

### `multiverse maintain gc`

Garbage-collects failed workspaces, cancelled runs, and quarantine entries.

```bash
multiverse maintain gc --dry-run                           # show what would be deleted (default)
multiverse maintain gc --apply                             # actually delete
multiverse maintain gc --apply --no-export-required        # skip the EXPORTED marker requirement
multiverse maintain gc --apply --apply-to-promoted         # also consider promoted artifacts (use with care)
multiverse maintain gc --retention-failed 86400            # keep failed workspaces for 24 h (seconds)
multiverse maintain gc --retention-cancelled 3600          # keep cancelled runs for 1 h
```

By default, `gc` requires an `EXPORTED` marker file before deleting promoted artifacts. Pass `--no-export-required` to delete without it. `--apply-to-promoted` includes promoted artifact bundles as candidates — this is a destructive operation; use only after exporting.

### `multiverse migrate-state-dir`

Relocates the state directory (database + store) from a pre-M1 location to the resolver's chosen location. Run this once when upgrading installations that stored state in a non-standard location.

```bash
multiverse migrate-state-dir --from /old/path --to /new/path   # preview
multiverse migrate-state-dir --from /old/path --to /new/path --apply
```

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| Launch fails before container start | Manifest references stale dataset/model rows. | Regenerate the manifest from Configure or re-register the stale object. |
| `executor crashed: unverified_local` | Running Docker path with `--strict` but image has no registry digest. | Remove `--strict` (the default is open for local builds). Slurm path: pass `--accept-degraded` if the SIF has no OCI source. |
| Run reaches `FAILED` | Container non-zero exit, Docker launch failure, or validator refusal. | Open the artifact/workspace logs and inspect `failure_reason`. |
| Run reaches `RECOVERY_PENDING` | Promotion or recovery found data that requires user decision. | Use recovery/quarantine reports before deleting anything. |
| MLflow has no successful entry | Projection sync is pending or failed. | The artifact bundle is still authoritative; run `multiverse maintain mlflow-sync` later. |
| Host evaluation dependencies missing | Docker is unavailable and `multiverse[eval]` is not installed. | Run `make setup`, then retry evaluation. |
| SQLite state looks wrong | Index drift or DB loss. | Run `multiverse maintain rebuild-index` against the state and store roots. |
| `multiverse run` cannot import Docker SDK | The active environment was not synced from project dependencies. | Run `uv sync --group dev`, or install the package with its declared dependencies. |
| Catalog is empty after upgrading | Pre-0.3.0 registries are not read. | `multiverse migrate` (idempotent). |
