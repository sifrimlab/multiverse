# Apptainer Executor — Implementation & Rollout Plan (v2)

**Repo:** `sifrimlab/multiverse` (mvr) · **Scope:** greenfield Apptainer execution path
**Optimize for:** correctness / reproducibility guarantees first · **Scheduler:** deferred behind an adapter

> **v2 changes:** fixes three defects in v1 that would have caused implementation divergence —
> (a) the run registry must be **engine-global**, not per-workspace, because `list_by_labels` is a
> global crash-recovery query; (b) "byte-identical bundles" is **impossible** (manifests carry
> attempt ids and timestamps) so the equivalence gate is now a defined **payload digest** (§3);
> (c) **no execution cache exists** in mvr, so nothing is "bypassed" by the determinism probe.
> Adds: enforceability matrix (§5), resolve-on-submit rule (§7.2), anti-goals (§10), and
> file/test-level deliverables per phase.

---

## 0. Framing

### 0.1 What already exists (reuse — do not rebuild)
The Docker path is **already engine-agnostic** and **already contains the Apptainer identity
machinery**. The work is *"supply a real, tested `ContainerEngine`"*, not *"write a second executor."*

| Component | File | Relevance |
|---|---|---|
| `RunExecutor` protocol | `mvd/executor.py` | `async execute(*, record, kernel)`; all state changes via `kernel.transition()`; honours `record.cancel_requested`. |
| Production executor | `mvd/docker_executor.py` | admission → strict guard → workspace → `supervisor.launch` → poll `reconcile_one` → exit classify → EVALUATING → `PromotionSaga` → ARTIFACT_SUCCESS → projection. **Engine-agnostic.** Already calls `engine.sif_digest_for(...)`, builds `SIF_DIGEST`, sets `built_by="apptainer-pull-runtime"` when `engine.name.startswith("apptainer")`, and calls `verify_runtime_identity_matches_source`. |
| Engine protocol | `docker_supervisor/client.py` | `ContainerEngine`: `launch/list_by_labels/inspect/logs/stop/kill/remove` + `ContainerState`/`ContainerInfo`; `InMemoryContainerEngine` fake. |
| Supervisor | `docker_supervisor/supervisor.py` | `DockerSupervisor(engine=…)`; launches via `engine.launch`; **reconciles by label** via `engine.list_by_labels`. |
| Cancellation | `docker_supervisor/cancel_saga.py` | calls `engine.stop(container_id, timeout=grace)` then `engine.kill(container_id)`; **both must be idempotent and tolerate an already-exited run.** |
| Identity | `artifact/image_identity.py` | `ImageIdentity` with `SIF_DIGEST`; `built_from` back-pointer; `is_strict_acceptable == bool(built_from)` for SIF. **Done — do not modify.** |
| Substrate | `broker/`, `promotion/`, `journal/`, `gc/`, `evaluation/`, `doctor/` | inherited unchanged. |

### 0.2 Discard (untested → greenfield)
`multiverse/apptainer/{engine,fake,images,state}.py`, `multiverse/mvd/slurm_executor.py`,
`multiverse/doctor/slurm_probe.py` (keep as *reading material only*; re-derive).
**Move to `attic/` in the first commit** so the diff is legible; delete once replaced.

### 0.3 The correctness backbone
**Bare local Apptainer is the reproducibility reference implementation. Every scheduler MUST
produce payload-identical bundles to it.**

1. Apptainer enters as a `ContainerEngine` (`LocalApptainerEngine`) behind the existing
   `DockerSupervisor` + executor → inherits admission, promotion, cancellation, the dual-digest
   invariant, and projection unchanged.
2. A scheduler is **not** a second executor and does **not** drive the engine remotely. The batch
   script runs the **identical in-allocation reference path** (`mvr run-local <frozen-job>`); the
   outer adapter only *submits, polls, collects*. Scheduled and local bundles then differ only in
   *where* they ran (hardware-class fields), never in *what* was produced.
3. The gate is an **equivalence harness** (§3): same frozen job, local vs scheduled → identical
   **payload digest**.

> **Why not make the scheduler a `ContainerEngine`?** The protocol is synchronous and daemon-shaped
> (`launch`, then poll `list_by_labels`). A scheduled job is detached and asynchronous; forcing it
> into that shape re-implements correctness at a distance — exactly how the discarded
> `slurm_executor.py` would have drifted.

### 0.4 Scope boundary
Execution path only. Inherits the **current** contract (`contract/paths.py`:
`/input/data.h5mu`, `/output/job_spec.json`) as-is. The SPEC-01 contract generalization (typed task
contract, `/run/job_spec.json`, `/input/assets/`, reference channel) is a **parallel workstream**;
when it lands only `contract/paths.py` + mount wiring change — engine and adapter are untouched.

---

## 1. Decisions to make before coding (each was a guess-point in v1)

| # | Decision | Ruling for this plan | Consequence if reversed |
|---|---|---|---|
| D1 | Apptainer = engine or executor? | **`ContainerEngine`** | Reversal duplicates admission/promotion/cancel; drift risk. |
| D2 | Where does run state live? | **Engine-global registry** `<state_root>/apptainer/runs/<container_id>.json` | Per-workspace state makes `list_by_labels` (global) impossible. |
| D3 | Who owns the exit code? | **Detached wrapper script**, not the orchestrator process | If the orchestrator owns it, an orchestrator crash loses the exit code forever. |
| D4 | Does the scheduler resolve anything? | **No — resolve on submit, execute from a frozen job description** | Re-resolution in-allocation can re-pull a moved tag → different image, silent divergence. |
| D5 | Is the SIF digest a reproducibility key? | **No — runtime witness only.** Comparability rests on `built_from` (source OCI digest). | Using SIF bytes as a key makes every rebuild "irreproducible". |
| D6 | Equivalence compares…? | **Payload digest** (§3), not bundle bytes | Bundle bytes always differ (attempt id, timestamps). |
| D7 | Workspace permissions | **Do not `chmod 0o777`** (Apptainer runs as the invoking user) | 0777 on shared HPC FS may violate site policy; also pointless. |
| D8 | Unenforceable isolation (net/mem) | **Probe → refuse under strict, or stamp degraded. Never silently drop.** | Silent drop = a strict-mode bundle whose guarantee is false. |
| D9 | Default executor during rollout | **Docker stays default**; `executor: apptainer` is opt-in config until Phase 2 passes | Flipping early exposes users to an unproven path. |

---

## 2. The `ContainerEngine` adaptation (daemonless ⇄ daemon-shaped)

This is the one place the existing seam is genuinely stretched. Specify it fully or implementations
will diverge.

### 2.1 Registry (D2)
- Location: **`<state_root>/apptainer/runs/<container_id>.json`** — engine-global, one file per run.
- Contents: `container_id`, `labels{}`, `pid` (wrapper pgid), `workspace`, `sif_path`,
  `sif_sha256`, `source_digest`, `started_at`, `exit_file`, `state_hint`.
- Written **atomically** (temp + `os.replace`) before the wrapper is spawned, so a crash between
  write and spawn is recoverable as "launched, unknown" rather than invisible.
- Retained **through promotion** (see §2.5) and cleaned by GC — *not* on process exit.

### 2.2 `container_id` minting
There is no daemon to assign one. Use **`apptainer-<physical_attempt_id>`** (stable, human-greppable,
survives restart). Do **not** use the pid — pid reuse breaks identity after a reboot.

### 2.3 `launch()` — must return immediately
`apptainer exec` blocks; the executor expects a detached launch then polling. Therefore:

```
setsid sh -c 'apptainer exec <flags> <sif> <cmd> > container.log 2>&1;
              printf %s "$?" > <exit>.tmp && mv <exit>.tmp <exit>'
```
- `setsid` (new session/pgid) so the run **survives orchestrator death** (D3).
- Exit written **temp + rename** → readers never see a partial code.
- `<exit>` and `container.log` live in the attempt workspace; the registry records their paths.
- Return `ContainerInfo(container_id=…, state=RUNNING, labels=…)`.

### 2.4 State mapping (`inspect` / `list_by_labels` / `reconcile_one`)
| Registry + filesystem observation | `ContainerState` | `exit_code` |
|---|---|---|
| registry exists, no exit file, pgid alive | `RUNNING` | — |
| exit file present and parseable | `EXITED` | parsed int |
| registry exists, no exit file, pgid **dead** | `EXITED` | `1` (+ reason `lost_without_exit_file`) |
| no registry entry | `UNKNOWN` | — |
- `list_by_labels` scans the registry dir and filters on labels (mirrors the Docker label query).
- Liveness check: `os.kill(pgid, 0)` — cheap, no `ps` parsing.

### 2.5 `stop` / `kill` / `remove` / `logs` / `sif_digest_for`
- `stop(container_id, timeout)` → `SIGTERM` to the **process group**, wait ≤ timeout. Idempotent;
  a missing/exited run is success, not an error (CancelSaga depends on this).
- `kill(container_id)` → `SIGKILL` to the process group. Idempotent.
- `remove(container_id, force)` → **tombstone the registry entry** (mark removed), do not unlink
  yet. **Why:** `_compose_runtime_identity` calls `sif_digest_for(container_id)` at *promotion*
  time, i.e. after exit. Deleting on exit would lose the SIF digest and silently drop the runtime
  identity from the manifest.
- `logs(container_id)` → bytes of `container.log` (executor already tolerates absence).
- `sif_digest_for(container_id)` → `sif_sha256` from the registry, or `None`.

### 2.6 Import hygiene (CI gate)
The repo already grep-gates the kernel hot path against `docker`. Add the mirror:
`multiverse/apptainer/**` **MUST NOT** import `multiverse.mvd.*`, and the kernel **MUST NOT** import
`multiverse.apptainer.*`. Wiring happens only at the composition root (`cli_entrypoints` / builder).

---

## 3. The payload digest (D6) — the comparison basis for every correctness test

Two runs can never produce identical bundles: `ArtifactManifest` carries `physical_attempt_id`,
`produced_at`, and a saga-issued `owner_token`. Define once, in code, and reuse everywhere:

```python
def payload_digest(bundle_dir: Path) -> str:
    """sha256 over the sorted (path, sha256) pairs of *result-bearing* entries."""
    entries = read_manifest(bundle_dir).artifacts
    rows = sorted(
        (e.path, e.sha256) for e in entries
        if e.path not in VOLATILE_ENTRIES        # logs / telemetry / orchestrator.log
    )
    return sha256("\n".join(f"{p}\t{d}" for p, d in rows).encode())
```
- `VOLATILE_ENTRIES` = `{"run.log", "container.log", "orchestrator.log", "telemetry.json"}` —
  anything containing timestamps or host paths. Keep the set in one module; a test asserts nothing
  outside it varies between two same-node runs.
- This is the concrete, present-day stand-in for SPEC-01's **result digest** (as opposed to the
  **record digest** = whole-bundle integrity, already covered by the checksum sidecar). When SPEC-01
  lands, `payload_digest` is renamed, not redesigned.
- **No execution cache exists in mvr** (only a kernel idempotency index for submit dedup), so the
  determinism probe has nothing to bypass — it simply runs twice.

---

## 4. Phase 0 — Seam lock & fake-first scaffolding
*Neither the `apptainer` binary nor a cluster required.*

**Deliverables**
1. `attic/` quarantine of §0.2 files.
2. Rename `MvdDockerExecutor` → `MvdContainerExecutor`; keep `MvdDockerExecutor = MvdContainerExecutor`
   alias. **No behaviour change.** (`grep -rn MvdDockerExecutor` to enumerate call sites.)
3. `multiverse/apptainer/fake.py` → `InMemoryApptainerEngine(ContainerEngine)` mirroring
   `InMemoryContainerEngine`, plus settable `sif_digest_for()` and `built_from`.
4. `multiverse/apptainer/registry.py` → the §2.1 registry (atomic write, label scan, tombstone),
   pure stdlib, no subprocess. Testable in isolation.
5. `payload_digest` + `VOLATILE_ENTRIES` in `multiverse/artifact/payload.py` (§3).
6. Import-hygiene CI gate (§2.6).

**Tests**
`tests/apptainer/test_registry.py` · `test_engine_contract.py` (fake satisfies `ContainerEngine`;
drives `MvdContainerExecutor` to ARTIFACT_SUCCESS with a `SIF_DIGEST` manifest whose `built_from` is
set) · `test_payload_digest.py` (stable under differing attempt ids/timestamps).

**Exit criteria** CI green, no `apptainer` binary, no cluster; the seam decision is explicit in code.

---

## 5. Phase 1 — `LocalApptainerEngine` (the reference implementation)

### 5.1 SIF materialization — `apptainer/images.py`
- `materialize_sif(source_oci_digest_ref) -> SifRef`: `apptainer pull` from
  `docker://<name>@sha256:<digest>` into a **content-addressed SIF cache keyed by the *source OCI
  digest*** (`<state_root>/apptainer/sif/<source-digest>.sif`) — the key is deterministic even
  though SIF bytes are not.
- Record `sif_sha256` (runtime witness) + `source_digest`.
- Set **`APPTAINER_CACHEDIR`/`APPTAINER_TMPDIR` to controlled paths**, never `$HOME` — home quota
  exhaustion is the single most common HPC failure here.
- **Pull requires network.** Compute nodes usually have none → materialization happens on the
  submitting/login host, **before** submit (§7.2).

### 5.2 Launch flags — properties, not incantations
Specify the **required property**; the doctor probe pins the exact flags for the site's Apptainer
version (flag semantics shift across 1.x, and asserting exact equivalences here would be a guess):

| Required property | Mechanism (probe-confirmed) |
|---|---|
| No host `$HOME`/`/tmp`/cwd/env leakage | `--containall` (or `--contain --cleanenv --no-home`), explicit `--pwd` |
| Only declared binds | `--bind <input>:/input/data.h5mu:ro`, `--bind <workspace>:/output:rw` |
| Deterministic env | inject **only** contract env + normalization set — see §5.3 |
| No network (strict) | `--net --network none` **if enforceable** (§6), else refuse/stamp |
| GPU when requested | `--nv`; record GPU count/model |
| Writable `/tmp` inside if the image needs it | `--writable-tmpfs` (explicit, not implicit) |

### 5.3 Environment injection
Because `--cleanenv`/`--containall` strips the host env, **the executor becomes the sole source of
container env** — precisely the guarantee we want. Inject via `--env KEY=VAL` / `--env-file`
(Apptainer 1.x) with `APPTAINERENV_`/`SINGULARITYENV_` prefixes as the probe-selected fallback.

Contract env: `MVR_INPUT_DATA_PATH`, `MVR_OUTPUT_DIR`, `MVR_JOB_SPEC_PATH` (+ `MULTIVERSE_LOG_LEVEL`).
Normalization set: `TZ=UTC`, `LC_ALL=C.UTF-8`, `PYTHONHASHSEED=<derived>`,
`OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS` pinned.
*`PYTHONHASHSEED` is read at interpreter start, so setting it as container env is correct — it must
never be set by model code.*

### 5.4 Wire-up
Inject `LocalApptainerEngine` → `DockerSupervisor` → `MvdContainerExecutor`. **No executor edits**
beyond the Phase-0 rename: `_compose_runtime_identity` now fires for real, and
`verify_runtime_identity_matches_source` enforces `built_from == source.value`.

**Guard interaction (state explicitly — implementers conflate these):**
1. *Pre-launch*, strict mode checks the **source** identity (`unverified_local` → refused before any
   SIF work).
2. *At promotion*, the dual-digest check compares the **runtime** SIF identity's `built_from` against
   the source. Because `_compose_runtime_identity` only sets `built_from` when the source kind is
   `registry_digest`/`build_context_hash`, a degraded-mode SIF run yields a
   non-strict-acceptable identity that is **recorded, not promoted as strict**.

**Manual smoke recipe (document in the PR):** pull by digest → run one real model → inspect
`artifact_manifest.json` for `image_identity.kind == "sif_digest"` and `built_from == <source>`.

**Exit criteria** A real model image runs under bare local Apptainer and promotes ARTIFACT_SUCCESS
with a `SIF_DIGEST` manifest carrying the correct `built_from`; an `unverified_local` source is
refused under strict.

---

## 6. Phase 2 — Correctness hardening (the heart of a correctness-first rollout)

### 6.1 Enforceability matrix — the honest part (D8)
Apptainer cannot always enforce what Docker enforces. Each row: **probe → strict refuses, or
degraded stamps.** Never silently drop.

| Guarantee | Docker | Apptainer reality | Required behaviour |
|---|---|---|---|
| Network isolation | daemon-enforced | `--net` typically needs setuid/CNI config; rootless is limited | probe; strict **refuses** if unenforceable; degraded stamps `network_isolation: unenforced` |
| Memory limit | `mem_limit` enforced | needs cgroups-v2 delegation; often unavailable | probe; record `mem_limit_enforced: bool`; **never** claim a limit that isn't applied |
| OOM detection | daemon reports | inference only | local: exit 137 + cgroup `memory.events`; under Slurm: `sacct` is authoritative |
| SIF mount | n/a | needs loop devices **or** unprivileged squashfuse | probe; fallback = extracted **sandbox** dir, which changes the witness to a *tree digest* → stamp as a distinct runtime-identity flavour |
| GPU passthrough | `--gpus` | `--nv` + host driver libs | probe; refuse GPU jobs when unavailable |
| Rootless vs setuid | n/a | changes all of the above | probe once, record in the bundle's environment fingerprint |

### 6.2 Verification matrix
| Guarantee | Test |
|---|---|
| Host isolation | pollute host `$HOME`/`$TMPDIR`/env → assert container env is exactly contract + normalization set |
| **Dual-digest (crown jewel)** | positive: `built_from == source` → promotes. **negative (required red test):** forged mismatch → run **FAILS at manifest compose**, no promotion |
| Strict gating | SIF without `built_from` refused; unenforceable network under strict refused |
| Env normalization | `TZ`/`LC_ALL`/`PYTHONHASHSEED`/thread caps identical across two runs |
| Hardware fingerprint | GPU model/driver/CUDA, CPU ISA level, gpu_count, thread counts recorded |
| Crash resilience (D3) | kill the orchestrator mid-run → wrapper completes → `reconcile_one` recovers the exit code from the exit file |
| Lost-run handling | delete the exit file, kill the pgid → `EXITED`/`lost_without_exit_file`, not a hang |
| Cancellation | `stop` then `kill` on a live run; **and** both on an already-exited run (must be no-ops) |
| Same-node determinism | run twice → compare `payload_digest`; stamp bitwise / statistically-stable / nondeterministic |

**Exit criteria** every row passes, negatives included; the determinism class is stamped into the
run record; the enforceability probe results appear in the bundle.

---

## 7. Phase 3 — Scheduler adapter (deferred, scheduler-agnostic)

### 7.1 The adapter seam — the only new abstraction
```python
class SchedulerAdapter(Protocol):
    name: str
    def submit(self, *, script: Path, resources: ResourceRequest, workspace: Path) -> Handle: ...
    def poll(self, handle: Handle) -> SchedState: ...        # PENDING/RUNNING/DONE/FAILED
    def cancel(self, handle: Handle) -> None: ...
    def accounting(self, handle: Handle) -> ExitInfo: ...     # exit code, oom, walltime, maxrss
```
- **`LocalAdapter`** (bare subprocess) = the reference and permanent correctness oracle.
- Submitted script = *stage* → **`mvr run-local <frozen-job.json>`** → *collect*.

### 7.2 Resolve-on-submit, execute-from-frozen (D4) — correctness-critical
`mvr run-local` accepts a **fully resolved, frozen** job description: source OCI **digest** (never a
tag), SIF path (already materialized, §5.1), dataset path + fingerprint, params, **derived seeds**,
thread pinning, strict/degraded decision, enforceability probe results.
**In-allocation code makes no resolution decisions.** Rationale: a compute node re-resolving a tag
could pull a different image; re-deriving a seed could diverge. Resolution happens once, on the
submitting host, and is shipped.

### 7.3 First real adapter: Slurm
- `submit` = `sbatch` generated script; `poll`/`accounting` = `sacct`/`scontrol` **reconciled with
  the wrapper exit file** (disagreement is itself a triaged infra classification); `cancel` = `scancel`.
- Feed `ExitInfo` into the broker's existing `classify_exit`.
- **Node-local staging:** stage SIF and input **by digest, checksum after copy**; always stage the
  SIF to node scratch (shared-FS container startup is a latency/metadata sink); stage datasets below a
  size threshold, shared-FS above; threshold from the doctor's filesystem classification.

### 7.4 Equivalence harness — the merge gate
`tests/apptainer/test_local_vs_scheduler_equivalence.py`: one frozen job, run via `LocalAdapter` and
via the Slurm adapter (fake scheduler in CI, real in the HPC smoke lane) → **identical
`payload_digest`**. An adapter is not "done" until this passes.

### 7.5 Prove the seam is scheduler-agnostic
Add a second trivial adapter (e.g. serial `LocalBatchAdapter`) so PBS/LSF later are adapters, not
forks. Requires zero executor/engine changes — that is the assertion under test.

---

## 8. Phase 4 — Cluster operations
- **Broker admission** — reservation journaled *before* submit; GPU accounting from the fingerprint.
- **Appraiser** — estimate (walltime, memory high-water) from broker history keyed by (image digest,
  dataset size, task type); **first run of a new stratum = calibration pilot** (short truncated job)
  that doubles as the determinism bitwise screen. Outputs: node-hour estimate + interval, partition
  suggestion, predicted determinism class, **affordability gate** against a declared budget —
  **never** an efficiency report.
- **Preemption/checkpoint** — opt-in `/output/checkpoint/`, **atomic write (temp+rename)** because
  grace periods vary by site and are sometimes zero; requeue → partial re-run splice into the same
  lineage.
- **Failure triage** — contract violation / resource kill (`sacct`) / infrastructure / model error
  into the run record, so "my bug or the machine's" is answered automatically.
- **Doctor** — re-derived probes: `apptainer` present + version, rootless vs setuid, `--nv`,
  loop/squashfuse, network-isolation enforceability, cgroup delegation, cachedir writability,
  filesystem classification, partition/QOS reachability.

---

## 9. Phase 5 — Conformance & fixtures (threads through all phases)
- Golden fixtures from **Phase 1 onward**, not at the end: equivalence, dual-digest ±, host
  isolation, determinism stamp, strict refusals, crash recovery.
- **Fake-first CI** (`InMemoryApptainerEngine` + fake `SchedulerAdapter`) — no binary, no cluster.
  Separate **opt-in HPC smoke lane** (tagged, not per-PR) runs the real binary + real scheduler.
- **Version matrix**: pin blessed Apptainer versions; smoke-test flag differences across 1.x.

---

## 10. Anti-goals (do **not** do these, even if they look like improvements)
1. Do **not** make the scheduler a `ContainerEngine` (D1).
2. Do **not** resolve images/seeds inside the allocation (D4).
3. Do **not** use the SIF digest as a reproducibility key (D5).
4. Do **not** compare whole-bundle bytes for equivalence (D6).
5. Do **not** `chmod 0o777` the workspace (D7) — Apptainer runs as the invoking user.
6. Do **not** claim an isolation/limit the site cannot enforce (D8).
7. Do **not** delete the registry entry on process exit — promotion still needs the SIF digest (§2.5).
8. Do **not** let `multiverse/apptainer/**` import `multiverse.mvd.*`, or the kernel import
   `multiverse.apptainer.*` (§2.6).
9. Do **not** modify `artifact/image_identity.py` — the identity model is already correct.
10. Do **not** flip the default executor before Phase 2 passes (D9).

---

## 11. Sequencing
```
Phase 0 (seam + fakes) ─▶ Phase 1 (local engine) ─▶ Phase 2 (correctness) ─▶ Phase 3 (scheduler) ─▶ Phase 4 (cluster ops)
                          └───────────── Phase 5 fixtures thread through all ─────────────┘
```
- **0→1→2 is the critical path** and delivers the whole correctness story on a single node — usable
  immediately for local reproducible benchmarking, before any scheduler exists.
- **3 is gated on 2**: you cannot prove a scheduler equivalent to a reference that isn't yet proven clean.
- **4 can start against the fake adapter**, independent of scheduler choice.
- **Rollback:** `executor: apptainer` stays opt-in config; Docker remains default until Phase 2 is green.

### First PR (one reviewable, no-behaviour-change diff)
Quarantine `attic/`; rename to `MvdContainerExecutor` + alias; add `InMemoryApptainerEngine`,
`apptainer/registry.py`, `payload_digest`; add the import-hygiene gate and the three Phase-0 tests.
