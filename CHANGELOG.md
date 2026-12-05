# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased] — 0.3.0.dev0

Release gate for 0.3.0: the Docker golden path on a real workstation
(`RELEASING.md`). Package version is `0.3.0.dev0` so bundles from unreleased
code never claim 0.2.0.

### Added
- Sweeps through the daemon: `multiverse runs submit` drives each sweep's
  Optuna study client-side, every trial runs in the daemon as an identified
  SPEC-01 job; `multiverse run` records sweep trials in the launch cohort.
- Sweeps on a scheduler: `multiverse hpc submit` drives the study from the
  login node, one frozen scheduled job per trial (reservation released as
  each finishes); study and handles live in `--workdir`, so re-running resumes.
- GUI v2 parity: broker-backed admission preview, live monitor, Status tab
  (daemon, projection probe, MLflow URI), per-bundle MLflow sync, sweep
  submission via a detached `runs submit` driver, old `?tab=` slug redirects.
- Imported legacy runs can be hidden (journaled tombstone on a LEGACY_IMPORT
  attempt; survives `rebuild-index`).
- Committed fixture store (`tests/fixtures/store`): a 24-cell `tiny.h5mu`
  (regenerates byte-identical) and a numpy/h5py `toy` contract-v2 model.
  The nightly Docker lane builds it and runs
  `scripts/release/check_docker_golden_path.sh` end to end.
- Local Apptainer execution (opt-in, Docker stays default):
  `multiverse run --backend apptainer` or `globals.backend: apptainer`.
  `LocalApptainerEngine` detaches a wrapper that owns the exit code (survives
  orchestrator crashes), tracks runs in an engine-global registry
  (`<state>/apptainer/runs/`), and pulls SIFs only by OCI digest into a cache
  keyed by that digest (ADR 0002). Bundles carry a `sif_digest` runtime
  identity with `built_from = <source digest>`.
- Apptainer enforceability probe (network isolation, memory limit, GPU,
  setuid/rootless, version). Strict mode refuses unenforceable network
  isolation; degraded runs record what was not enforced.
- `artifact_manifest.json` gains optional `runtime_environment`: host
  fingerprint (CPU ISA level, GPUs, CUDA, thread vars) plus engine facts.
- Run manifest v2 (`multiverse.app.manifest`): one schema for the kernel
  path and simple mode, `extra=forbid`, aggregated errors with stable codes,
  decimals authored as strings, explicit `replicates`, inline or catalog
  datasets/models. `convert_v1` converts both legacy schemas with notes.
- `multiverse.app.plan.build_plan`: typed Plan with SPEC-01 job ids, seed
  tables, per-job identity grade, claim boundary and a dry-run report.
  Hyperparameters are typed from each model's schema (identity uses
  canonical decimal strings; containers still receive numbers).
- Catalog binding log (`multiverse.catalog`): append-only, hash-chained,
  file-locked `events.jsonl` replacing the two overlapping registries;
  `verify()` detects tampering. `multiverse migrate [--dry-run]` imports both
  legacy DBs idempotently (asset_registry wins conflicts, each reported).
- New command tree (`multiverse.cli`, imports only `multiverse.app`):
  `multiverse manifest convert` and `multiverse manifest plan` (dry-run with
  job ids, seeds, grades, claim boundary).
- Kernel verb `tombstone_run` (8th verb, ADR 0003): journaled hide of a
  terminal run; the index projects it into `hidden_runs`, listings exclude
  hidden runs, and `rebuild-index` / kernel replay preserve it.
- One error contract for both kernel clients: `InProcessClient` now raises the
  same `ApiError` codes as the socket client (`NOT_FOUND`, `INVALID_ARGUMENT`,
  `INTERNAL`), pinned by a shared contract suite.
- `RunService`: submits a v2 Plan (strict refusal up front), carries the
  SPEC-01 job id, replicate index, seed table and identity grade in each run's
  options; container `PYTHONHASHSEED` is the SPEC-01 derived value.
- `multiverse daemon start|status` (long-lived kernel on
  `<state>/kernel.sock`, keeps the index projected) and
  `multiverse runs submit|list|show|cancel|hide`.
- `AdmissionPreview` (`multiverse.app.admission.preview`): asks a scratch
  broker, seeded with the journal's in-flight reservations, to admit the
  plan — the preview is the broker's own decision. v2 runs reserve their
  declared `mem_limit` at admission (legacy runs still reserve 256 MiB).
- `multiverse runs submit --skip-completed`: resume over the index only, keyed
  by SPEC-01 job id (hidden runs do not count as completed).
- Container contract v2 (`spec/SPEC-02-container-contract.md`, frozen path
  table): `/run/job_spec.json` (read-only, outside `/output`),
  `/input/eval/data.h5mu`, `/input/assets/<name>`, reference never mounted
  into model runs. `multiverse.contract.layout.model_run_layout` is the single
  source of mounts (explicit read-only modes) and contract env for Docker and
  Apptainer. The v2 job spec carries `job_id`, `replicate_index`, the SPEC-01
  seed table and asset digests, and is copied into the bundle.
- Manifest v2 `assets:` (path + digest); asset digests enter the SPEC-01 job id
  and are verified against the bytes before submit.
- Worker SDK: `ASSETS_DIR`, `asset_path(name)`.
- Scheduler seam (`multiverse.scheduler`, never imports the kernel):
  `SchedulerAdapter` with `LocalAdapter` (reference), `LocalBatchAdapter`
  (serial; proves the seam is generic) and `SlurmAdapter` (sbatch/sacct/
  scancel, wrapper exit file reconciled with accounting, OOM from sacct).
- Resolve-on-submit frozen jobs (`multiverse.app.frozen`) and
  `multiverse run-local FROZEN` (no pulls, no re-probing; staged SIF verified
  against the frozen checksum). `multiverse hpc submit|collect`
  (experimental). Equivalence harness: local, local-batch and Slurm runs of one
  frozen job yield identical payload digests.
- `multiverse run --failed-only` (M3 partial re-run): re-runs only jobs whose
  attempts all failed — not succeeded ones, not never-run ones.
- Failure triage (M3): every failed run is classed `contract_violation`,
  `resource_kill`, `infrastructure`, `model_error` or `refused`, with advice
  and (for model/contract failures) the log tail — derived from the recorded
  failure reason and logs, shown by `multiverse run`, `runs show` and GUI v2.
- GUI v2 gains dataset/model registration (Catalog tab; through
  `CatalogService.register_dataset/register_model`, which wrap the hardened
  writers, sync the catalog and fingerprint) and a Report tab (comparison
  tables, permutation tests, CSV/LaTeX downloads).
- GUI v2 preview (`?ui=v2`, R5): Catalog (fingerprint), Plan & Run (dry-run,
  submit to the daemon), Results (index only, verify, journaled hide; legacy
  imports marked) as thin views over `multiverse.app` via a synchronous
  facade (`multiverse.app.gui_api`). Tested headless with Streamlit AppTest;
  a CI gate keeps it importing only the app layer.
- Registration reaches the catalog immediately (R6): after a successful
  `data register` / `model register` (or the old names) the catalog syncs, and
  a newly registered dataset with a processed file is fingerprinted (content
  digest + `n_obs`), making it strict-acceptable at once (`--no-fingerprint`
  skips the hashing).
- `multiverse migrate` also imports legacy run history (R6): each legacy
  `runs` row (+ `run_metrics`) becomes a `LEGACY_IMPORT` journal record
  (`legacy-<run_id>`), projected by `rebuild-index` as `LEGACY_<status>` with
  `legacy_import: true` and degraded provenance — listed, never a kernel run.
  Idempotent; the legacy DB is only read.
- `multiverse report --output DIR [--launch ID] [--csv F] [--latex F]`:
  comparison tables from evaluation results; replicates grouped into mean ± sd,
  single runs stamped "n=1: no uncertainty estimate", runs on different
  dataset bytes never share a table; LaTeX uses booktabs with the n=1 footnote
  and bundle names in the caption.
- `multiverse report` prints pairwise model comparisons per metric: exact
  permutation test on replicate scores (unpaired — evaluators report
  aggregates, not per-instance scores), Holm-corrected per metric family;
  pairs with an n=1 side are listed as not testable. "difference" vs
  "indistinguishable from noise" (architecture §8.8).
- `multiverse manifest template [--task embedding]`: a commented v2 manifest.
- `multiverse model wrap --script S --env requirements.txt|environment.yml`
  (M4 environment-capture wrapper): generates a contract-v2 model directory
  (adapter run.py reading MVR_* paths, Dockerfile for pip or micromamba,
  model.yaml, schema) from a script exposing `embed(input_path, params, seed)`;
  the result passes `multiverse dev --run`.
- `multiverse dev MODEL_DIR [--run]` (M4 dev-kit, no kernel): model.yaml,
  registration hardening, contract v2, hyperparameter schema, hardcoded
  contract paths, provenance-grade lint with the fix; `--run` executes the
  entrypoint on the host against a generated fixture under contract-v2 env and
  validates outputs with the promotion contract. All built-in models pass.
- Reviewer mode (`multiverse.verify`, no kernel/journal/catalog imports):
  `multiverse verify BUNDLE [--json] [--require-strict]` checks the manifest
  sidecar and every artifact's bytes, grades each noun (image, runtime SIF with
  dual-digest check, dataset, assets), reports the claim boundary, payload
  digest, platform version/commit, contract layout and enforced isolation.
  `multiverse bundle export` writes a byte-deterministic `.tar.gz`;
  `bundle import` refuses unsafe members and removes a bundle that fails
  verification. v2 bundles record the dataset content digest.
- v2 `run --simple`: same kernel path, bundles at `<output>/<job-name>/`;
  pinned against the legacy simple runner (identical prediction artifact).
  `--evaluate` (a flag that never evaluated anything) now says so.
- `multiverse catalog list|verify|fingerprint`: `fingerprint` records each
  dataset's SPEC-01 content digest and `n_obs` once (making it
  strict-acceptable); a legacy re-sync never erases a recorded fingerprint.
- SweepService (`multiverse.app.sweeps`): v2 manifests run `sweep:` blocks as
  Optuna studies; every trial is a PlannedJob with its own SPEC-01 job id
  (sampled values are part of its identity) and seed table. The Optuna logic
  moved to `multiverse.sweep`; `multiverse.runner.tuner` re-exports it.
- `multiverse run` (R4 first switch): v2 manifests run through PlanService +
  RunService with the legacy `--output` layout; `--dry-run` for v1 and v2;
  `--seed` overrides `global_seed`. v1 runs are unchanged. The catalog is
  imported from the legacy registries automatically on first use (announced).
- `determinism_class()`: same-node bitwise / not-bitwise stamp from payload
  digests.
- `multiverse.canonical`: SPEC-01 reference implementation (RFC 8785
  canonical JSON constrained per §2, canonical decimals by lexeme arithmetic,
  blob/json/tree digests, job id, model/eval input keys, stratum key,
  hardware class, HKDF seed derivation) with a frozen fixture corpus in
  `spec/fixtures/spec01.json`, cross-checked against an independent
  implementation.
- SPEC-01 erratum E1 (ADR 0004 Q1): every seed in the job spec is a canonical
  decimal string of an unsigned integer — §2.3's rule applied, not an
  exception. `canonical.parse_seed_table` / `multiverse.worker.job_seeds` parse
  exactly (never via float) and reject JSON numbers, non-canonical strings,
  over-wide values and missing consumers; negative fixtures in
  `spec/fixtures/spec01.json`.
- `multiverse hpc submit --clusters <name>` for multi-cluster Slurm sites
  (e.g. VSC `wice`); the cluster is kept on the job handle so `sacct`,
  `scancel` and a later `hpc collect` find the job.
- `tests/fixtures/store/models/toy/container/Apptainer.def`: build the toy
  fixture on hosts without Docker (degraded: no `built_from`).

### Fixed (found by real runs on a cluster)
- Every model's `Singularity.def` produced a broken SIF. `pip` was not on
  `PATH` in `%post`, and `%files` copied the package one level too deep, so
  `multiverse.worker` was missing. Now `/opt/conda/bin` is on `PATH` and the
  package is copied to `/opt/multiverse/multiverse`.
- The worker's UMAP failed on datasets over 4096 cells with fresh
  environments: newer pynndescent returns a `csr_array` that scanpy 1.10/1.11
  cannot read (`getnnz`). The worker falls back to exact kNN for the plot.
- Apptainer jobs for a model without a SIF or a pinned digest failed in the
  executor. Pre-flight now refuses them up front with how to build one.
- GUI submissions recorded no launch, so Report could not evaluate them: the
  record was read from the index before the daemon had projected the run.
- A daemon served any plan whatever its backend. It now records its backend
  (`daemon.json`) and refuses the other one; `daemon status` prints it.
- `model build-sif` builds from the checkout that holds the `.def` file and
  caches images under `<state root>/cache/apptainer` when
  `APPTAINER_CACHEDIR` is unset, instead of `$HOME`.
- A model's hyperparameter schema defaults never reached the container, so a
  job without `params` ran mofa with `n_factors=None` (`int(None)` in
  mofapy2). The plan fills the defaults into what the container receives;
  job ids still cover only the job's own parameters.
- Runs that were RUNNING when the daemon's node session ended stayed "active"
  for ever after a restart. The daemon now ends them at boot (FAILED,
  CANCELLED or RECOVERY_PENDING by how far they got) and logs each one.
- SIFs (1–4 GB each) filled a small `$VSC_DATA` quota. `MULTIVERSE_SIF_DIR`
  now sets where `build-sif` writes them, the GUI's builds included.
- `mlflow-sync` against a `sqlite:///` store wrote bundles into `./mlruns` of
  the current directory (the checkout). New experiments keep artifacts next
  to the database, or in `$MULTIVERSE_MLFLOW_ARTIFACTS`.
- Evaluation failed on every real dataset with a fresh environment: scIB's
  leiden metric passes strided kNN slices to umap-learn 0.6, which only
  accepts C-contiguous arrays (numba TypingError). The evaluator makes
  scib-metrics' neighbour subsets contiguous.
- A dataset with one batch (or one cell type) failed evaluation with
  `KeyError: 'Batch correction'`: a disabled scIB family is now omitted, not
  passed with every metric off.
- Container evaluation could not write when the launch was recorded under a
  symlinked path (on VSC `/data/leuven/...` is `/vsc-hard-mounts/...`): every
  path is bound under the name the config uses and its real name.
- The GUI's "Sync to MLflow" reported every success as a failure (it expected
  `synced`, the sync says `TRACKING_SYNCED`) and made a new MLflow run per
  click; it now reuses the attempt's run (synced runs are tagged
  `multiverse.physical_attempt_id`).
- Synced MLflow runs had only `params_hash`, so sweep trials looked alike.
  They now carry the run's hyperparameters, model, version and seed, taken
  from `job_spec.json` when it matches the manifest's `params_hash`.

### Changed
- Evaluation on Apptainer hosts runs in a container, not on the host:
  `multiverse eval --backend apptainer` runs the evaluation SIF built from the
  new `docker-env/evaluation.def` (the Dockerfile's Python stack, with R and
  kBET from conda-forge), with the Docker backend's same-path binds. `auto`
  tries Docker, then Apptainer, then the host; the GUI's Apptainer mode uses
  the SIF.
- `multiverse runs submit --backend` overrides the manifest's backend.
- `multiverse hpc submit` records each workdir for its state root, and makes
  the workdir a launch directory that `hpc collect` back-fills.
- `multiverse hpc submit --scheduler slurm` no longer requires `--experimental`
  (the M3 exit criterion, the real-cluster equivalence check, passed); the
  flag is accepted and ignored with a note. `make run-slurm` submits through
  `hpc submit` (extra Slurm flags via `SLURM_ARGS`) instead of the removed
  `run --backend slurm` route.
- `multiverse hpc submit` takes Slurm resources from the manifest's `slurm:`
  blocks (global, then per job; CLI flags are the defaults), `gpu: true`, and
  the manifest's `accept_degraded`, and converts v1 manifests in memory — what
  the previous runner's `--backend slurm` route accepted.
- `multiverse run` always runs on the kernel path; Slurm manifests are refused
  before any image is built, with a pointer to `multiverse hpc submit`.
- `scripts/release/check_slurm_equivalence.sh` passes `--accept-degraded` to
  both halves (the local reference half refused degraded images).

### Added (GUI)
- GUI v1's features are back in GUI v2, each with its own route
  (`?tab=catalog|configure|run|results|report|analysis|status|settings`, plus
  `?run=`, `?experiment=`, `?study=` deep links). Plan & Run is split into
  **Configure** (compatibility matrix, per-model or per-dataset settings,
  visible hyperparameter tuning with log-scale ranges and choices, load a
  manifest into the form, save path) and **Run** (resource ledger and
  admission waves, GPU and label pre-flight, launch monitor with event log and
  cancel, live MLflow metrics). Results gains metrics, plots, a log viewer,
  provenance, Re-run, Cancel and Open in MLflow; Catalog gains model-from-
  fields and remove; Report lists Slurm workdirs and shows scIB plots; new
  **Analysis** (MLflow experiments and runs, Optuna studies and trials) and
  **Settings** (where MLflow and Optuna live; Docker data root).
- The MLflow UI and the Optuna dashboard run as containers of the GUI's
  runtime, built, started and stopped from the sidebar: Docker images from
  `docker-env/*.Dockerfile`, or SIFs from the new `docker-env/mlflow.def` and
  `optuna.def`. The MLflow image now matches the client (3.12.0) and Optuna is
  pinned; the entrypoints take host, port and store paths from the environment.
- A top-level **Runtime** switch (Docker | Apptainer), saved per state root.
  Every view follows it. Catalog shows and builds the runtime's containers.
  Plan & Run plans for it (overriding the manifest's `backend`, like
  `--backend`), offers its missing containers, and submits to the daemon,
  or in Apptainer mode to Slurm (`hpc submit`, detached). Results lists the
  runtime's runs, plus Slurm jobs per workdir (status, Collect, Cancel,
  triage, bundles). Report evaluates on the host in Apptainer mode. Status
  shows the runtime's requirements. The sidebar starts and stops the
  runtime's daemon.
- `tests/fixtures/scale_state.py`: the GUI v2 scale fixture (replaces
  `synthetic_registry.py`), with `--time` to time every view.
- Apptainer SIF builds from the GUI: Catalog → *Build an Apptainer SIF* runs
  `multiverse model build-sif` detached for the selected models (Select all;
  one after another, one log) and shows the log; the models table
  shows each model's SIF (and whether it is degraded); with `backend:
  apptainer`, Plan & Run offers *Build missing SIFs*.

### Changed (catalog inversion)
- The catalog event log (`<state root>/catalog/events.jsonl`) is the only
  dataset/model registry. `data register`, `model register`, `--set-sif-path`,
  `model build-sif` and the GUI forms append catalog events directly
  (`multiverse/catalog/register.py`); re-registering an unchanged manifest
  appends nothing. Nothing writes `asset_registry.db` or the state-root
  `multiverse_state.db` any more, and planning no longer re-imports them
  (`ensure_catalog` is gone): a root that still has them and no catalog gets
  a note to run `multiverse migrate`, the one-way importer.
- `multiverse migrate --legacy-asset-db PATH` (with `--legacy-state-db`) reads
  registries outside the state root, such as a pre-M1 repo-root install.
- The GUI registers into its selected state root (no longer only the process
  state root); `multiverse init` creates the state root without a legacy DB.

### Removed
- The previous runner's run path (ADR 0004 Q7: removed once the Slurm
  equivalence check passed — VSC wICE, 2026-12-02, `RELEASING.md`):
  `multiverse run --old-runner` (now refused with an explanation) and the
  `globals.backend: slurm` / `--backend slurm` route.
- The legacy registry modules `multiverse.registry_db`, `multiverse.asset_registry`
  and `multiverse.registry` (nothing read or wrote them after the catalog
  inversion), with the pre-M1 "legacy DB in the checkout" refusal they carried:
  a repo-root registry now yields a note with the exact `multiverse migrate`
  command. `tests/fixtures/synthetic_registry.py` (GUI v1 scale fixture for the
  legacy DB) went too.
- `multiverse migrate-asset-registry`: prints its replacement,
  `multiverse migrate`, and exits 2.
- `multiverse slurm-submit` (deprecated in R4): prints its replacement,
  `multiverse hpc submit`, and exits 2.
- GUI v1 (`multiverse/gui.py`): `make gui` serves GUI v2 (`multiverse/gui_v2.py`),
  which took over every v1 capability first (manifest builder over the catalog
  with schema forms, sweeps and preprocessing overrides; build missing images;
  bundle file tree and downloads; register from fields; preprocess; evaluable
  GUI launches). v1's synthetic example-dataset button was dropped. `?ui=v2` is no longer needed; old `?tab=`
  links still land on their view.
- `multiverse.simple` (the separate simple-mode runner): `run --simple` is
  the kernel path with the simple bundle layout; equivalence is pinned against
  the removed runner's frozen output (`tests/fixtures/golden/simple_demo_pca`).
  `--no-image-pull` has no counterpart (the kernel path never pulls).
- `multiverse.runner` (`cli`, `mvd_entrypoint`, `mvd_inprocess`, `resume`,
  `tuner`): the registration verbs moved to `multiverse.registration_cli`; the
  `multiverse-cli` script is now an alias of `multiverse`. Sweeps live in
  `multiverse.sweep`.
- The kernel Slurm executor (`multiverse/mvd/slurm_executor.py`) and
  `multiverse/slurm/`: Slurm runs are frozen jobs submitted through
  `multiverse/scheduler` (`multiverse hpc submit`). `build_kernel` accepts
  `docker` and `apptainer` only.

## [0.2.0] — M0 "trustworthy baseline"

### Added
- Test CI (`.github/workflows/tests.yml`): unit + integration on every PR with
  fake engines.
- `multiverse.app.compose.build_kernel`: the single composition root for
  kernels and executors.
- Platform provenance: bundles record the real package version and git commit
  (`MULTIVERSE_GIT_COMMIT` overrides the commit).
- `CITATION.cff`, this changelog, ADR 0002 (single OCI image source) and
  ADR 0003 (application-layer replacement, legacy freeze).
- `spec/SPEC-01` and the design documents under `design/`.
- R0 characterization: golden CLI flag surface
  (`tests/characterization/`) and the capability parity checklist.

### Changed
- `multiverse model build-sif` derives the SIF from the pinned OCI digest by
  default (ADR 0002): `--from-digest name@sha256:…` or the catalog's recorded
  digest → pull by digest, recorded as non-degraded with `built_from`. The
  def-file / docker-daemon methods remain and now say their SIFs are degraded.
  `make build-sif FROM_DIGEST=…`; `SIF_METHOD` no longer defaults to def-file.
- Hiding a run means "not acceptable as my result" (ADR 0004 Q4):
  `--skip-completed` re-runs hidden successful jobs and says how many.
- The previous runner warns when a local job's `mem_limit` exceeds the 256 MiB
  its admission reserves (behaviour unchanged; ADR 0004 Q3); the GUI admission
  preview states which runner it models.
- Contract v2 is **provisional** (ADR 0004 Q2): models declare
  `contract_status: v2-provisional` (all built-in models do; `model wrap`
  emits it; `multiverse dev` warns when missing). The marker is recorded in the
  catalog (`multiverse catalog list --provisional`) and stamped into every
  bundle (`runtime_environment.contract.status`). SPEC-02 sets the change rule
  (additive, else a degraded-mode shim) and an end-of-M4 decision deadline;
  `design/DESIGN-PARTNER.md` describes the partner the gate needs.
- New command names (APP-LAYER-REDESIGN §4.1): `data register|preprocess`,
  `model register|build|build-sif`, `maintain gc|rebuild-index|mlflow-sync`,
  `eval`, `init`. The old names still work for one release and print a
  deprecation notice (`slurm-submit` points to `hpc submit`). Makefile and docs
  use the new names.
- Release process (ADR 0004 Q6/Q7): `RELEASING.md`, nightly real Docker and
  Apptainer lanes (`.github/workflows/nightly.yml`), and the release scripts
  `scripts/release/check_docker_golden_path.sh` (blocks 0.3.0) and
  `check_slurm_equivalence.sh` (M3 exit; triggers removal of the previous
  runner).
- **`multiverse run` is cut over to the new application layer** for v1 and v2
  manifests and manifest-less runs: catalog-based planning (v1 converted in
  memory, notes printed), SPEC-01 job ids and seeds, contract-v2 layout for
  contract-v2 models, image auto-build (`--no-build`), label pre-flight
  warnings, manifest-less cross-join that skips completed pairs. Bundle
  directory names now end in the job id prefix. `--old-runner` keeps the
  previous runner for one release; Slurm stays on it until `multiverse hpc`
  is validated on a real cluster.
- The Slurm path (`multiverse slurm-submit`, `multiverse run --backend slurm`)
  is experimental and requires `--experimental`.

### Removed
- `multiverse-rebuild-metrics` entry script (its module no longer existed).
- Tests for APIs that no longer exist (`multiverse.models`,
  `registry_db.recover_orphaned_runs`, the legacy docker_runner fallback).

### Changed
- All seven built-in models declare `contract_version: 2.0.0` (their code
  already reads paths through the env-driven worker SDK, so images need no
  change). Contract-v1 images run as degraded; strict v2 plans refuse them.
- Containers (Docker and Apptainer) get `TZ=UTC`, `LC_ALL=C.UTF-8` and a
  seed-derived `PYTHONHASHSEED`; these override manifest-supplied values.
- Apptainer workspaces are no longer made world-writable (only Docker needs it).
- The pre-M1 Apptainer engine (`RealApptainerEngine`, tag/daemon image
  classification, per-run sidecars) moved to `attic/`.

### Fixed
- The default GUI's "Delete Run Record" removed index rows directly, so the
  next `rebuild-index` resurrected the run (APP-LAYER-REDESIGN defect 1). It
  now journals a tombstone through the session's kernel (survives
  rebuild-index), refuses to hide a still-active run, and says when it can only
  fall back to a non-durable index removal.
- The daemon, `runs` commands and legacy-run import kept kernel state directly
  in the shared state root, where the legacy registry DB already lives under
  the same filename as the index (`multiverse_state.db`, both with a `runs`
  table). Kernel state at the shared root now lives in `<state_root>/kernel/`.
- Re-running an identical job on the new runner either collapsed silently onto
  the earlier attempt (the kernel's submit idempotency key is derived from
  manifest + options) or, had it run, would have crashed promotion into
  RECOVERY_PENDING because the deterministic bundle folder already existed.
  Bundles now live at `<experiment>_<dataset>_<model>_<jobid12>/attempt-<id12>/`
  (deterministic job folder, unique immutable bundle per attempt), and
  RunService keys each submission so retries still dedupe but a deliberate
  re-run is a new attempt (ADR 0004 Q5).
- `docs/RUNNER.md` documented `multiverse run --simple <file> --out <dir>`,
  which fails to parse; it is `run --simple --manifest <file> --output <dir>`.
  Caught by the new docs-as-tests check, which pins every `multiverse ...`
  command in README/docs code to a real command and real flags.
- v2 runs on datasets imported from the legacy registries validated
  embeddings against 0 rows (no `n_obs` in the registry). The catalog reader
  now reads `n_obs` from the HDF5 metadata when it is not recorded, and a plan
  refuses a dataset whose `n_obs` is still unknown instead of using 0.
- A dual-digest violation crashed the run into RECOVERY_PENDING (illegal
  PROMOTING -> FAILED transition) instead of failing it; the check now runs
  before any success state. `built_from` is the digest the engine witnessed,
  so the check is no longer tautological.
- `multiverse migrate-asset-registry` was documented but unreachable; it now
  dispatches.
- Planner tests no longer leak mock modules into `sys.modules`, which made the
  real-Docker integration tests fail spuriously.
