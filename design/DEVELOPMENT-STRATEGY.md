# multiverse — Development Strategy to a Solid, Usable Platform

**Repo:** `sifrimlab/multiverse` · **Companion to:** `APPTAINER-ROLLOUT-PLAN-v2.md`, `platform_architecture_v6.md`, `SPEC-01`
**Assumed capacity:** ~1–1.5 FTE (estimates scale linearly; treat them as relative sizing, not promises)

---

## 1. Bottom line

The Apptainer plan (v2) is technically sound, but as a *strategy* it attacks the wrong bottleneck
first. Running the repository's own test suite shows the core is healthier than the plan assumed —
and less protected than anyone would want:

- The **kernel path is in good shape**: 681 tests pass; every failure is legacy-architecture rot or
  missing data, not a bug in the mvd kernel, journal, broker, or promotion saga.
- **Nothing protects it**: CI runs only `docs.yml`. The 86 test files run on no pull request.
- **Two architectures coexist** (legacy runner/`registry_db`/`docker_runner` vs the mvd kernel), and
  the legacy layer is where the rot accumulates.
- **The README promises the untested path**: it tells HPC users to use `multiverse slurm-submit`, which
  is wired to the `MvdSlurmExecutor` you have declared untested.
- **The platform cannot cite itself**: zero tagged releases, and every bundle is stamped with a
  hardcoded `mvd_version = "0.1.0-mvd"` regardless of the code that produced it.

A reproducibility platform whose own provenance and test discipline are unenforced is the first thing
to fix — and it is cheap. So the strategy is: **make the baseline trustworthy (M0), then build
Apptainer on a protected foundation, freeze the contract before any image ecosystem grows on it, and
reach a cite-ready 1.0 with a real external user before chasing the v6 north star.**

---

## 2. Evidence from the repository

| Finding | Evidence | Strategic implication |
|---|---|---|
| Core kernel path is healthy | `pytest tests/unit tests/integration`: **681 passed**, 31 failed, 26 skipped, 4 collection errors | Build on it; don't rewrite it. |
| Failures are rot, not bugs | 24 fail on missing `store/models/<slug>/container/Singularity.def` (untracked data); 5 import removed `multiverse.models`; 2 call removed `registry_db.recover_orphaned_runs`; 1 imports removed `evaluate.aggregate_results`; 3 need the optional `worker` extra | Delete or rewrite legacy tests; make data-dependent tests use committed fixtures. |
| No test CI | `.github/workflows/` contains only `docs.yml` | A correctness-first plan with no CI is unenforced. Highest-leverage fix in the repo. |
| Two architectures | `runner/cli.py` comments: "docker_runner.py is unsupported legacy code"; "legacy runs table"; "recover_orphaned_runs removed in G6"; ~7k lines across legacy runner + GUI | Contributors can't tell what's canonical; every new feature must be wired into both or one rots. |
| GUI straddles both | `gui.py` imports legacy registry modules **and** kernel/index | GUI must be repointed to the canonical path before legacy can be deleted. |
| README advertises untested HPC | README: "On HPC clusters with Slurm and Apptainer, use the Slurm path… `multiverse slurm-submit`"; CLI constructs `MvdSlurmExecutor` | Trust risk *today*. Relabel experimental now; and discarding `slurm_executor.py` breaks this CLI unless handled in the same PR. |
| Multiple composition roots | `MvdDockerExecutor(` constructed in `runner/mvd_entrypoint.py` and `runner/mvd_inprocess.py`; `slurm-submit` builds its own | A new engine would be wired N times. Consolidate into one factory first. |
| Two image sources | `Makefile` has `build-sif` + per-model `build-*`; tests require a `Singularity.def` per model; the v2 plan pulls SIFs from OCI digests | Docker and Apptainer runs of "the same model" are only provably comparable if both derive from **one** OCI digest. Decide now (§4, S1). |
| Platform version not in provenance | `mvd_version: str = "0.1.0-mvd"` default in the executor; zero git tags | Every bundle mis-states what produced it. Fix before any external user creates bundles. |
| Contract is single-cell-shaped | `/input/data.h5mu`, `batch_key`, `cell_type_key` in the job spec; pyproject `description = "…multimodal data integration methods"` | The general-purpose ambition needs the contract freeze (SPEC-01 path table) *before* images and wrappers proliferate. |

---

## 3. What "solid and usable" means for v1 — and what is explicitly deferred

### 3.1 The v1 promise (one sentence, testable)
> *A researcher can register a dataset and a handful of models, run a battery on a workstation
> (Docker) or a single HPC node (Apptainer), and receive promoted, verifiable bundles and a comparison
> report they can trust, cite, and hand to a reviewer — on a released, versioned platform.*

Every milestone below either delivers a piece of that sentence or protects it.

### 3.2 In scope for 1.0
- Docker and **single-node** Apptainer execution, both from **one OCI image source**.
- Slurm as the first scheduler adapter, behind the scheduler-agnostic seam.
- Contract v2 frozen (SPEC-01 path table: `/run/job_spec.json`, `/input/assets/`, conditional
  `/input/train/`, reference channel), with the existing built-in models migrated.
- Strict/degraded modes with the enforceability probe; dual-digest invariant; payload digest.
- Replicates as a manifest noun; n=1 stamped as "no uncertainty estimate".
- `doctor` as the first-run experience; failure triage; partial re-run of failed cells.
- A model-onboarding dev-kit (`dev`) and one environment-capture wrapper.
- Comparison report + LaTeX/CSV export; `bundle export`/`verify` (reviewer mode, no `--rerun` yet).
- Tagged, versioned releases; platform version + commit in every bundle.

### 3.3 Deferred to the north star (v6 architecture, post-1.0)
Witness network and Tier-E/S attestations, merge assertions, reference sealing lifecycle and
holder-scoring, DSSE/Sigstore signing, RO-Crate/WRROC deposit, execution cache, determinism-probe
economics beyond a same-node double run, appraiser beyond a basic estimate, task-type packages beyond
2–3 core types, multi-tenancy. **These are good ideas; none is required for the v1 promise.** Writing
this list down is itself a strategy decision: it stops the architecture's ambition from starving the
product of a release.

---

## 4. Five strategic decisions

**S1 — One image source of truth: the OCI digest.**
Docker runs the OCI image; Apptainer runs a SIF *derived from that same digest*
(`docker://<name>@sha256:…`). This is what makes the dual-digest invariant meaningful — a Docker
bundle and an Apptainer bundle of the same model are provably the same model because both point at
one source digest. Consequences: the per-model `Singularity.def` path is either **generated**
(`Bootstrap: docker` / `From: <name>@sha256:<digest>`) or retired; `make build-sif` becomes
"materialize SIF from digest"; the 24 `.def` tests are rewritten to assert *derivation from a pinned
digest*, not file existence. Hand-written `.def` files with floating bases (`From: ubuntu:22.04`) are
not reproducible and must not be the canonical path.

**S2 — One canonical architecture: the mvd kernel.**
The legacy runner layer is frozen immediately (no new features), the GUI is repointed to the
kernel/index, and legacy modules are deleted on a published schedule. Canonicality is enforced
mechanically: an import-graph test that fails if the canonical composition root reaches a legacy module.

**S3 — Contract freeze before the image ecosystem grows.**
The Apptainer *engine* is contract-agnostic and can proceed immediately. But anything users will build
on — model images, wrappers, templates, the external design partner's models — waits for the contract
v2 freeze, because "contract paths cannot change after wrappers ship." The cost of ignoring this is
rebuilding every image twice.

**S4 — CI is the correctness substrate.**
"Correctness first" means nothing that isn't run on every PR. CI runs unit + integration tests with
fake engines (no Docker daemon, no Apptainer binary, no cluster) on every PR; a nightly lane runs a
real Docker golden path; an opt-in tagged lane runs real Apptainer + Slurm. The docs' golden path is
executed in CI ("docs as tests") so the README can never again promise an untested command.

**S5 — Honest surface area.**
Anything not tested is labelled experimental in the CLI (`--experimental` gate) and the docs, today.
The platform's claims about reproducibility apply to the platform first: released versions, version +
commit in provenance, a CHANGELOG, and a citation file.

---

## 5. Milestone roadmap

Each milestone ends in something a user can do that they could not do before, and leaves the system
releasable. Sizing assumes ~1 FTE.

### M0 — Trustworthy baseline · ~2–3 weeks · *prerequisite for everything*
*User-visible outcome:* the README only promises what works; the main branch can't silently break.

1. **CI on every PR**: `pytest tests/unit tests/integration` with the `worker` extra installed and
   fake engines. Red CI blocks merge.
2. **Clear the 31 failures + 4 collection errors**: delete tests of removed legacy APIs
   (`multiverse.models`, `recover_orphaned_runs`, `aggregate_results`) or port them to the kernel
   equivalents; make the `.def` tests fixture-based pending S1.
3. **Committed fixture store**: a tiny synthetic dataset + a toy model image buildable in CI, so no
   test depends on the untracked `store/`.
4. **Experimental gating**: `slurm-submit` behind `--experimental`; README's HPC section relabelled
   "experimental, not yet validated"; this is done **in the same PR** that later quarantines
   `slurm_executor.py`, so the CLI never points at deleted code.
5. **Single executor factory**: one composition root (`build_executor(config) -> RunExecutor`) used by
   `mvd_entrypoint`, `mvd_inprocess`, and the CLI. Adding an engine becomes one change.
6. **Platform provenance**: derive `mvd_version` from package metadata and stamp the git commit;
   add `CHANGELOG.md`, `CITATION.cff`; cut **`v0.2.0`** as the first tagged release.
7. **Freeze the legacy layer** (S2): no new code in legacy modules; publish the deletion schedule.

**Exit:** green CI on main; zero failing or uncollectable tests; a tagged release whose bundles carry
the real version and commit; README contains no untested instructions.

### M1 — Single-node Apptainer · ~4–6 weeks · *= Apptainer plan v2 Phases 0–2*
*User-visible outcome:* opt-in `executor: apptainer` on a workstation or single node produces
promoted bundles with verified dual-digest identity.

Execute v2 Phases 0–2 with these amendments (§6): engine wired through the M0 factory; SIF
materialized from the OCI digest per S1; enforceability probe results recorded in the bundle.

**Exit:** v2 Phase-2 verification matrix fully green in CI (fake engine) and in the tagged Apptainer
lane (real binary); Docker remains the default.

### M2 — Contract v2 freeze · ~4–6 weeks · *parallel with M1 (WIP limit: these two only)*
*User-visible outcome:* a contract that can describe more than one task shape, frozen and documented.

1. Land SPEC-01 into a `spec/` directory (or repo) as normative text with its first fixtures.
2. Implement the frozen path table: `/run/job_spec.json`, `/input/assets/<name>`, conditional
   `/input/train/`, `/input/reference`, `telemetry.json`; environment normalization in the runner.
3. Migrate the built-in models (PCA, MultiVI, MOFA, Mowgli, Cobolt, TotalVI) to contract v2, with a
   compatibility shim that runs v1-contract images under degraded mode, stamped.
4. Replicate index in sweep expansion; job id per SPEC-01.
5. **Design-partner gate**: before the freeze is declared, at least one model whose task is *not*
   "embed a multimodal matrix" is wrapped against the draft contract. If the contract can't express
   it, the freeze waits.

**Exit:** contract v2 path table declared frozen; all built-in models pass the conformance fixtures
under both Docker and Apptainer; one non-native task type expressed end-to-end.

### M3 — HPC usable · ~4–6 weeks · *depends on M1 + M2*
*User-visible outcome:* a researcher submits a battery to Slurm and gets bundles payload-identical to
a local run, with failures explained.

Apptainer plan v2 Phases 3–4, scoped to 1.0: `SchedulerAdapter` seam + Slurm adapter, resolve-on-
submit/frozen job descriptions, node-local staging with checksum-after-copy, local-vs-Slurm
equivalence harness as merge gate, failure triage taxonomy, re-derived doctor probes, partial re-run of
failed cells, opt-in atomic checkpoints. Appraiser limited to "estimate from history, refuse without
history"; calibration pilots deferred.

**Exit:** equivalence harness green on a real cluster; `slurm-submit` loses `--experimental`; README
HPC section rewritten from the CI-executed golden path.

### M4 — Adoption & onboarding · ~4–6 weeks · *starts once M2's freeze lands*
*User-visible outcome:* bringing a new model takes under a day, and a stranger can follow the docs.

1. `multiverse dev`: local contract-conformance checklist + provenance-grade lint against fixtures,
   no kernel required.
2. Environment-capture wrapper: conda/venv + entrypoint script → deterministic build context.
3. `init --task <type>` templates for the 2–3 core task types; manifest linting with the
   authored-as-strings rule for decimals.
4. Docs-as-tests: GETTING_STARTED and ADDING_A_MODEL executed in CI.
5. Comparison report: n=1 stamp, paired tests where replicates exist, LaTeX/CSV export.
6. **Design partner #1** (internal, another lab project) runs a real benchmark end-to-end; their
   friction log is the M4 backlog.

**Exit:** design partner onboards a model they wrote in under one working day, unaided by the core
team; their benchmark produces a citable bundle.

### M5 — Cite-ready 1.0 · ~2–3 weeks
*User-visible outcome:* a reviewer can verify a submitted benchmark.

`bundle export` / `import` with verify-on-import; `multiverse verify <bundle>` (integrity, per-noun
provenance grades, claim boundary — no `--rerun` yet); legacy layer deleted per the M0 schedule;
release `v1.0.0` with a Zenodo-archived tag and DOI for the *platform*.

**Exit:** a third party verifies a deposited bundle on a machine that has never run the kernel.

**Indicative total:** ~5–7 months at ~1 FTE. The order matters more than the dates.

```
M0 ─┬─▶ M1 (Apptainer engine) ──┐
    └─▶ M2 (contract freeze) ───┼─▶ M3 (HPC) ──▶ M5 (1.0)
                                 └─▶ M4 (adoption) ─┘
```

---

## 6. Amendments to the Apptainer rollout plan v2

1. **Wire through the M0 executor factory**, not into each composition root (v2 assumed one root;
   the repo has at least three construction sites).
2. **Discarding `slurm_executor.py` breaks `multiverse slurm-submit`** (it constructs
   `MvdSlurmExecutor`). The quarantine PR must gate or remove the CLI command and update the README in
   the same diff.
3. **§5.1 SIF materialization adopts S1 explicitly**: the SIF cache key is the source OCI digest; the
   Makefile `build-sif` target and the `.def` tests are realigned to "derive from pinned digest".
   Hand-written `.def` files become an unsupported, degraded path.
4. **Provenance**: the runtime fingerprint recorded by the Apptainer engine includes the platform
   version and commit (from M0), the Apptainer version, and rootless/setuid mode.
5. **Default stays Docker until M3's exit**, not merely until v2 Phase 2 — Phase 2 proves the engine;
   M3 proves the user experience.

---

## 7. Operating model

**WIP limit.** At most two milestones in flight (M1 ‖ M2 is the only planned overlap). For a small
team, parallelism beyond two is how everything stays 80% done.

**Definition of done (every PR).** Tests added; CI green; docs updated if user-facing behaviour
changed; CHANGELOG entry; no new code in frozen legacy modules.

**Quality gates (merge-blocking).** Unit + integration with fake engines; import-hygiene gates
(kernel ↛ docker/apptainer; apptainer ↛ mvd; canonical root ↛ legacy); SPEC-01 fixtures once they
exist; the local-vs-scheduler equivalence harness from M3.

**Release cadence.** Tag at every milestone exit (`v0.2` M0, `v0.3` M1/M2, `v0.4` M3, `v0.5` M4,
`v1.0` M5). Users and design partners pin releases, never `main`.

**Kill / pivot criteria.**
- If M2's design-partner gate fails twice, stop and redesign the task contract before building M3.
- If M4's onboarding target (< 1 day) is missed, freeze feature work and fix onboarding — it is the
  adoption bottleneck, not execution.
- If the Apptainer enforceability probe shows the target cluster can't enforce network or memory
  isolation, ship HPC as degraded-only and say so, rather than delay 1.0.

**Design partners.** Partner #1: an internal lab project (usability). Partner #2: a different task
type (generality), engaged during M2, *before* the freeze — never as a reward after 1.0.

---

## 8. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Correctness work outpaces usability; platform is rigorous but unused | High | M4 onboarding target + design partner as a gate, not an afterthought. |
| Contract freeze slips, images get built twice | Medium | S3; M2 before M4; v1-contract shim under degraded mode. |
| Legacy layer never gets deleted | High | Frozen in M0; import-graph gate; deletion is an M5 exit criterion. |
| Cluster can't enforce strict isolation | Medium | Enforceability probe; degraded-only HPC is an acceptable 1.0 outcome if stamped. |
| Scope creep from the v6 north star | High | §3.3 deferral list; any deferred item needs an explicit roadmap change to enter. |
| Single-maintainer bus factor | High | CI + docs-as-tests + spec-as-text make the system legible to a second contributor. |

---

## 9. First two weeks (concrete)

1. Add `.github/workflows/tests.yml`: install with `worker` extra, run unit + integration; make it
   required on `main`.
2. Fix or delete the 4 uncollectable modules and the 31 failing tests (§2).
3. Gate `slurm-submit` behind `--experimental`; relabel the README HPC section.
4. Derive `mvd_version` from package metadata + git commit; add `CHANGELOG.md` and `CITATION.cff`.
5. Introduce `build_executor(config)`; route both existing composition roots and the CLI through it.
6. Cut `v0.2.0`.
7. Write the one-page decision record for S1 (single OCI source) and S2 (legacy freeze) as ADR-0002
   and ADR-0003 in `docs/adr/`.

After these seven items, the Apptainer work starts on a foundation that can prove it didn't break
anything — which is the only kind of correctness-first that counts.
