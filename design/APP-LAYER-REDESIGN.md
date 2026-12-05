# Application Layer Redesign — Runner, Registry, CLI and GUI

**Repo:** `sifrimlab/multiverse` · **Approach:** greenfield design, incremental cutover, zero functionality loss
**Replaces:** decision S2 ("freeze and delete legacy") in `DEVELOPMENT-STRATEGY.md`
**Confirmed upstream decision:** S1 — every model image derives from one OCI digest

---

## 1. Summary

The application layer — everything between the user and the mvd kernel — is ~13,900 lines across
the runner CLI, the command entrypoints, two kernel bridges, simple mode, two registries, and the
Streamlit GUI. Its cost is not its size but its **redundancy**: the same responsibilities are
implemented two or three times, and the copies disagree. This document proposes a greenfield
replacement built around one rule:

> **Every user capability is implemented exactly once, as an application service. The CLI and the
> GUI are thin adapters over those services, and the kernel is reached only through its client
> protocol.**

The kernel, journal, index, broker, promotion saga, artifact model, gc, doctor probes and the
Optuna/MLflow integrations are **kept**; they are sound. What is rebuilt is the layer that composes
them. Target outcome: every existing capability preserved (§4), three correctness defects fixed
(§2.2), and roughly half the code — a target, justified by the duplication listed in §2.1, not a
promise.

---

## 2. What the current layer does wrong

### 2.1 Duplicated responsibilities (the efficiency problem)

| Responsibility | Implementations today | Evidence |
|---|---|---|
| Manifest schema + parsing | **2** — the mvd schema (`runner/cli.parse_manifest`) and the simple-mode schema (`simple/manifest.py`) | `_resolve_effective_seed_for_args`: "the simple manifest schema differs from the mvd one" |
| Dataset/model catalog | **2 SQLite DBs** with overlapping `datasets`/`models` tables — `multiverse_state.db` (`registry_db`) and `asset_registry.db` (`asset_registry`) — kept in sync by best-effort dual writes | `registry_db.mark_inactive`: "the legacy DB and the canonical asset_registry must not diverge" |
| Run listing | **3 sources** merged in the UI — legacy `runs` table (`_fetch_runs`), live kernel snapshots (`_fetch_mvd_runs`), the index (`_fetch_mvd_index_runs`) — then `_dedupe_runs` | `gui.py` Results tab |
| Job planning | **2** — `generate_execution_plan` (legacy table) and `generate_execution_plan_from_manifest` | `runner/cli.py` |
| Launching runs | **2 styles** — GUI runs an in-process kernel inside the Streamlit session (`mvd_inprocess.get_controller`) *and* shells out to the CLI via `subprocess.Popen` for registration/builds | `gui.py` `_mvd_controller_for_session`, `_stream_subprocess` |
| Kernel bridges | **2** — `mvd_entrypoint.py` (973 lines) and `mvd_inprocess.py` (943 lines), each constructing the executor | both construct `MvdDockerExecutor` |
| Memory admission | **2** — the broker, and a GUI re-implementation (`_wave_simulate`, `_committed_job_memory`) whose preview can disagree with the real admission | `gui.py` |
| GPU/host checks | **2** — doctor probes and GUI `_host_gpu_status` | `gui.py` |
| Manifest error rendering | **2** — CLI messages and GUI `render_manifest_errors` | `gui.py` |
| Entry scripts | **4** — `multiverse`, `multiverse-cli`, `multiverse-evaluate`, `multiverse-rebuild-metrics`, plus a forwarded `RUNNER_COMMANDS` set | `pyproject.toml`, `cli_entrypoints.py` |

**Unused asset:** `multiverse/client/` — a socket and an in-process implementation of the kernel's
seven verbs (`submit_run`, `cancel_run`, `query_run`, `list_runs`, `stream_events`, `health`,
`report_projection_status`) — is imported by nothing outside its own package. It is the seam this
redesign is built on.

**Dead code:** `--local` (raises `SystemExit`), `--concurrent` (no-op), `run_workflow_async`
(~300 lines, referenced nowhere), `runner/docker_runner.py` (empty file).

### 2.2 Correctness defects fixed by the redesign
1. **Non-durable delete.** GUI `_delete_run` deletes rows directly from the SQLite index. The index
   is a rebuildable projection of the journal, so the next `rebuild-index` resurrects every deleted
   run. *Fix:* delete becomes a journaled tombstone event (§3.4).
2. **The UI arbitrates truth.** Merging three run sources with `_dedupe_runs` means the GUI, not the
   journal, decides which record is real — and the legacy `runs` table can contradict the journal.
   *Fix:* run truth = journal; listing = index; no third source (§3.4).
3. **Canonical path depends on legacy state.** `run_via_mvd` opens `registry_db` (the legacy DB) just
   to plan jobs and read the backend. *Fix:* one catalog (§3.3).

---

## 3. Target architecture

### 3.1 Layers and dependency rule
```
   ┌──────────────┐   ┌──────────────┐   ┌─────────────────────┐
   │  CLI adapter │   │  GUI adapter │   │  (future) API/MCP   │   ← presentation: parsing, rendering only
   └──────┬───────┘   └──────┬───────┘   └──────────┬──────────┘
          └───────────┬──────┴──────────────────────┘
                      ▼
   ┌──────────────────────────────────────────────────────────┐
   │  multiverse.app  — application services (use cases)     │   ← the only place behaviour lives
   │  Catalog · Plan · Run · Sweep · Resume · Evaluation ·    │
   │  AdmissionPreview · Maintenance · Migration              │
   └──────┬─────────────────────┬──────────────────┬──────────┘
          ▼                     ▼                  ▼
   ┌──────────────┐   ┌──────────────────┐   ┌──────────────┐
   │ KernelClient │   │ Catalog store    │   │ Store/index  │   ← ports (interfaces) with adapters
   │ (socket |    │   │ (event log +     │   │ readers      │
   │  in-process) │   │  projection)     │   │              │
   └──────┬───────┘   └──────────────────┘   └──────────────┘
          ▼
   mvd kernel · journal · index · broker · executors · promotion   ← kept as-is
```
**Dependency rule, enforced by import-graph tests in CI:**
- `multiverse.cli` and `multiverse.gui` may import **only** `multiverse.app` (and presentation libs).
- `multiverse.app` may import kernel *client* types, catalog, store readers — **never** `streamlit`,
  `argparse`, `rich`, or executor/engine modules.
- The executor is constructed in **one** composition root (`multiverse.app.compose`), which is also
  where the Apptainer engine is wired (Apptainer plan v2, amendment 1).

Services take and return **typed request/response objects** (pydantic models already in the
dependency set), and return structured errors with stable codes. The CLI and GUI render the same
error objects — one validation message per problem, everywhere.

### 3.2 One manifest, one plan
- **One manifest schema** (versioned, `schema_version: 2`), aligned with SPEC-01: replicates as an
  explicit noun, decimals authored as strings, seed derivation by the spec's KDF.
- **One parser → one typed `Plan`**: the expanded job matrix (dataset × model × params × replicate),
  each job with its SPEC-01 job id and derived seeds, plus planned resources and image identities.
- `PlanService.plan(manifest)` powers *everything* that needs a plan: `run`, `run --dry-run` (the
  dry-run planner from the architecture: expanded matrix, storage footprint, per-job identity grade),
  resume, the GUI's Configure preview, and sweep setup.
- **"Simple mode" becomes an execution profile**, not a separate runner: `--profile simple` runs the
  same plan through the contract runner with no tracking, projection or daemon, producing the same
  portable artifact it does today. The 1,473-line parallel implementation and its second manifest
  schema go away; the capability stays.
- A v1-manifest reader converts existing `run_manifest.yaml` files (both schemas) to v2 with a printed
  diff, so no user manifest is stranded.

### 3.3 One catalog
- A single catalog replaces both databases. Truth is an **append-only catalog event log**
  (`dataset_registered`, `model_registered`, `model_image_bound` (OCI digest), `sif_materialized`,
  `asset_deactivated`, …); a SQLite **projection** serves queries and is rebuildable from the log —
  the same journal/projection discipline the kernel already uses, and the architecture's
  "names → digests binding log".
- Model registration records the **OCI digest** as the image identity (S1). `model build-sif`
  records a SIF *derived* from that digest. A manually supplied SIF path is accepted only as a
  stamped degraded binding (this preserves today's `--set-sif-path` without making it canonical).
- Dataset heuristics (`guesser.py`), ingestion hashing and model manifest parsing are kept as
  library code called by `CatalogService`.

### 3.4 Kernel access: a daemon and one client
- **`multiverse daemon`** runs a long-lived kernel behind the existing socket server. Runs no longer
  live inside a Streamlit session or a CLI process: closing the browser or the terminal does not
  orphan work, and the CLI and GUI see the same live state.
- **`KernelClient`** is the existing client protocol, with two adapters: `SocketKernelClient` (default
  for GUI and CLI) and `InProcessKernelClient` (tests, `--profile simple`, single-shot scripted use).
  One contract test suite runs against both adapters so they cannot drift.
- **New verb: `tombstone_run`.** A journaled event that hides a run from listings; the index projects
  it, so `rebuild-index` preserves it. Artifacts are untouched; physical removal stays the job of
  `maintain gc` under its retention policy. This replaces index deletion.
- **Run truth = journal, listing = index.** The legacy `runs`/`run_metrics` tables are retired;
  historical rows are imported once (§3.6).

### 3.5 Application services
| Service | Responsibilities | Reuses |
|---|---|---|
| `CatalogService` | register/update/list/show/deactivate datasets & models; preprocess dataset; build image (record OCI digest); materialize SIF; example-dataset generator | `ingestion`, `models_ingest`, `guesser`, `builder`, `dataloader` |
| `PlanService` | parse/validate/convert manifests; expand plan; dry-run report | SPEC-01 job id/seed functions |
| `RunService` | submit a plan; cancel; list (index); show; tombstone; stream events; build-missing-images precheck | `KernelClient` |
| `SweepService` | Optuna studies driven through `RunService` | `runner/tuner` logic |
| `ResumeService` | skip-completed via logical run id over the index only | `runner/resume` logic |
| `EvaluationService` | cohort evaluation (wraps today's cohort runner; becomes an eval run kind later without changing callers) | `evaluation/` |
| `AdmissionPreview` | "will this fit?" by calling the **broker's own admission logic in dry-run mode** — preview equals reality | `broker` |
| `MaintenanceService` | doctor, gc, rebuild-index, mlflow-sync, service status (MLflow/Optuna reachability) | `doctor`, `gc`, `index`, `projection` |
| `MigrationService` | import both legacy DBs + legacy runs; convert v1 manifests; migrate state dir / data folders | `asset_registry.migrate_from_legacy_db`, `migrate_data` |

### 3.6 Migrating existing user state (functionality includes history)
`multiverse migrate` (idempotent, with `--dry-run`):
1. Imports datasets/models from **both** `multiverse_state.db` and `asset_registry.db` into the catalog
   event log, resolving conflicts in favour of `asset_registry` (today's declared canonical) and
   printing every conflict.
2. Imports legacy `runs`/`run_metrics` rows as journal records of kind **`legacy_import`**, stamped
   with degraded provenance (they predate the kernel's guarantees). Historical runs stay visible in
   Results, clearly marked, and never masquerade as kernel-produced runs.
3. Converts v1 manifests on request.
4. Subsumes `migrate-state-dir`, `migrate-asset-registry` and `migrate_data`.

---

## 4. Functionality parity matrix

Every existing capability, its new home, and its disposition. **Drop** is used only for code that is
already dead today.

### 4.1 CLI
| Today | New | Disposition |
|---|---|---|
| `multiverse run --manifest M` (docker/slurm via mvd) | `multiverse run M [--backend docker\|apptainer\|slurm]` | keep |
| `--backend`, manifest `globals.backend` precedence | same precedence, resolved in `PlanService` | keep |
| `--seed` (> `globals.random_seed` > 42) | same precedence, one implementation | keep |
| `--strict` / `--accept-degraded` | same flags, all backends | keep |
| `--skip-completed` | `ResumeService` | keep |
| `--no-build` | `RunService` precheck flag | keep |
| `--evaluate` | `run … --evaluate` → `EvaluationService` after completion | keep |
| `--simple`, `--validators`, `--no-image-pull` | `--profile simple` (+ same flags) | keep (merged) |
| `--local`, `--input`, `--output`, `--models` | — | **drop** (already raises `SystemExit`) |
| `--concurrent` | — | **drop** (no-op) |
| — | `run M --dry-run` | **new** (plan preview) |
| `register-dataset --slug/--manifest/--update` | `multiverse data register` | keep |
| `preprocess-dataset --slug/--manifest/--dry-run` | `multiverse data preprocess` | keep |
| `register-model --slug/--manifest/--build/--set-sif-path`, `models register/build` | `multiverse model register\|build\|build-sif` | keep; `--set-sif-path` → stamped degraded binding |
| `build-sif` | `multiverse model build-sif` (derive from OCI digest, S1) | keep (redefined) |
| `init-db` | implicit on first use; `multiverse init` kept as explicit no-op-safe command | keep |
| `migrate-asset-registry`, `migrate-state-dir` | `multiverse migrate` | keep (merged) |
| `slurm-submit` | `multiverse run M --backend slurm` (behind `--experimental` until M3) | keep (merged) |
| `doctor` | `multiverse doctor` | keep |
| `gc`, `rebuild-index`, `mlflow-sync` | `multiverse maintain gc\|rebuild-index\|mlflow-sync` | keep |
| `evaluate`, `multiverse-evaluate` | `multiverse eval` | keep |
| `multiverse-rebuild-metrics` | `multiverse maintain rebuild-metrics` | keep |
| — | `multiverse runs list\|show\|cancel\|hide`, `multiverse daemon start\|stop\|status` | **new** (CLI parity with GUI) |

Old command names remain as **aliases that print a deprecation notice for one release**, so scripts
and docs keep working through the transition.

### 4.2 GUI (Streamlit, five tabs + sidebar)
| Today | New backing service | Disposition |
|---|---|---|
| Registry: welcome, example-dataset generator, dataset/model lists | `CatalogService` | keep |
| Registry: register dataset/model forms (currently via CLI subprocess) | `CatalogService` (direct call, no subprocess) | keep |
| Configure: dataset × model selection, hyperparameter forms from schema, seed prefill | `CatalogService` + `PlanService` | keep |
| Configure: sweep configuration, load existing manifest, run configuration | `PlanService` | keep |
| Run: memory/GPU admission preview (`_wave_simulate`, `_host_gpu_status`) | `AdmissionPreview` + `MaintenanceService` | keep (now matches the broker) |
| Run: build missing images, launch, skip-completed default | `RunService` | keep |
| Run: live monitor, event log, sweep merge | `RunService.stream_events` via daemon | keep (survives browser close) |
| Run: evaluate section | `EvaluationService` | keep |
| Results: list/filter by status, select, artifact tree, log viewer, downloads | `RunService` (index only) + artifact readers | keep |
| Results: delete run | `RunService.tombstone` | keep (now durable) |
| Results: MLflow context from job spec | `MaintenanceService` | keep |
| Analysis: MLflow tab, live metrics panel | projections | keep |
| Sidebar: observability/service status; Settings panel | `MaintenanceService`, user config | keep |
| Legacy tab-slug redirects (old bookmarks) | navigation adapter | keep |

---

## 5. Cutover plan (greenfield build, command-by-command switch)

The new layer is written from scratch — no refactoring of the old modules — but users are moved over
one capability at a time, each switch gated by parity tests.

**R0 — Characterization harness (folds into strategy M0, +1–2 weeks).**
Capture current behaviour before anything changes: golden CLI outputs (help, plan, validation errors
for a fixture set of good and bad manifests), the existing Playwright GUI tests in `tests/gui` turned
into required smoke flows (register → configure → run → results), and this document's §4 matrix as a
checklist. *Exit:* every row of §4 has at least one test.

**R1 — Domain core (~2–3 weeks).** Unified manifest v2 + parser + `Plan` with SPEC-01 job ids and
seeds; v1→v2 converter; catalog event log + projection. *Exit:* both legacy manifest schemas convert
and plan identically to today's job expansion on the fixture set.

**R2 — Services (~3–4 weeks).** The nine services of §3.5 against fakes (fake `KernelClient`, fake
catalog store). *Exit:* service tests green; `AdmissionPreview` agrees with the broker on a fixture
matrix.

**R3 — Daemon + client (~1–2 weeks).** `multiverse daemon`; `SocketKernelClient` /
`InProcessKernelClient` with one shared contract suite; journaled `tombstone_run` verb with index
projection. *Exit:* tombstoned runs survive `rebuild-index`; killing the GUI process does not affect
running jobs.

**R4 — CLI cutover (~2 weeks).** New `multiverse` command tree; switch command by command; delete each
old command's code as its parity tests pass; aliases with deprecation notices. *Exit:* `runner/cli.py`,
`mvd_entrypoint.py`, `mvd_inprocess.py`, `simple/` runner and the extra entry scripts deleted.

**R5 — GUI cutover (~3–4 weeks).** Rebuild each tab as a thin view over services, tab by tab, behind a
`?ui=v2` switch until all five pass their Playwright flows; then make v2 default and delete `gui.py`.
*Exit:* GUI imports only `multiverse.app` (enforced in CI).

**R6 — Migration and removal (~1–2 weeks).** `multiverse migrate` against copies of real user state
directories; delete `registry_db`, `registry`, and the legacy `runs` tables. *Exit:* a real
pre-redesign state directory migrates with zero data loss and historical runs visible as
`legacy_import`.

**Indicative total:** ~13–19 weeks at ~1 FTE.

---

## 6. Fit with the development strategy

- **S2 is replaced** by this document: the legacy layer is not frozen-then-deleted but replaced through
  R0–R6.
- **M0** gains R0 (characterization). Freezing new feature work in the old layer still applies — new
  capabilities are built only in `multiverse.app`.
- **M2 (contract freeze) and R1 share work**: the unified manifest is the SPEC-01-conformant manifest,
  so they should be one workstream, not two.
- **Apptainer (M1)** wires its engine through `multiverse.app.compose`. If M1 starts before R2, it uses
  the single executor factory from M0 and moves into `compose` during R2 — a one-file change.
- **WIP limit:** run M1 alongside R1–R3; start R4–R5 after M1 exits. Redesigning the GUI while the
  execution backend is also in flux is the combination most likely to stall both.
- **M3 (HPC) benefits directly**: Slurm jobs submitted through the daemon are monitored identically to
  local runs in both CLI and GUI.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| A capability nobody listed gets lost | R0 characterization tests + §4 reviewed with at least one current user before R4 starts |
| Existing user state fails to migrate | `migrate --dry-run`; run against copies of real state directories in R6; conflicts printed, never silently resolved |
| Daemon adds operational complexity for single users | `InProcessKernelClient` remains available; `multiverse gui` starts the daemon automatically if none is running |
| Streamlit's rerun model fights a live event stream | events polled from the daemon with a bounded fragment refresh (the pattern `_run_monitor_fragment` already uses) |
| Redesign starves Apptainer/contract work | WIP limit in §6; R4–R5 sequenced after M1 |
| Scripts using old commands break | one-release aliases with deprecation notices |

---

## 8. Decisions needed

1. **GUI stack.** Recommendation: keep Streamlit for this redesign — users know it, the Playwright
   tests exist, and once it is a thin client its weaknesses matter far less. A different stack
   (e.g. a small web app over an HTTP API on the daemon) is a reasonable post-1.0 option and this
   architecture makes it a pure presentation swap.
2. **Daemon as the default.** Recommendation: yes for the GUI and for `run` on workstations; in-process
   only for `--profile simple` and tests.
3. **Legacy run history.** Recommendation: import as `legacy_import` records (visible, clearly marked).
   The alternative — archiving the old DB read-only and not showing old runs — is simpler but loses
   functionality users currently have.
