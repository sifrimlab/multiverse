# Developer Guide

This guide collects the architectural contracts, CI gates, and test workflows maintainers need when extending Multiverse. For the full system map and data-flow schematics, read **[Architecture](ARCHITECTURE.md)** first.

---

## Local Development Setup

The control plane, CLI, Streamlit GUI, catalog, planner, and unit test suite are lightweight pure-Python packages with **zero heavy ML library requirements** on the host:

```bash
# Engine-neutral control-plane setup (no Docker daemon required):
make install            # uv sync --group dev
make init               # initialize state root (store/, catalog/)
make register-models    # register the 7 built-in models into catalog/events.jsonl

# Add Docker SDK support when developing against a local Docker daemon:
make install-docker     # uv sync --group dev --extra docker
make build-evaluate     # build Docker scIB evaluation image
make services-up        # optional: Docker Compose MLflow + Optuna

# Optional: host-side GUI + fallback evaluation stack:
make setup              # uv sync --group dev --extra eval
```

Evaluation runs inside a container by default (`multiverse-evaluate` Docker image from `docker-env/evaluation.Dockerfile`, or `multiverse-evaluate.sif` built automatically from `docker-env/evaluation.def` on Apptainer hosts), keeping the host environment lean.

---

## Running the Test Suite

```bash
make test                                       # run full pytest suite
uv run pytest tests/unit                        # fast unit tests (fakes only: no Docker, no Apptainer, no Slurm)
uv run pytest tests/characterization            # CLI flag surface & docs-as-tests verification
uv run pytest tests/integration                 # real Docker / Apptainer integration lanes
uv run pytest tests/gui                         # headless Streamlit AppTest & Playwright GUI flows
```

### Test Architecture ("Fake-First CI, Real Nightly & Cluster Gates")

```text
tests/
  unit/                Pure-Python tests using InMemoryContainerEngine, InMemoryApptainerEngine & fake SchedulerAdapter.
  characterization/    cli_surface.json golden CLI contract, test_docs_commands.py, and PARITY.md.
  integration/         End-to-end real engine runs (test_mvd_real_docker_engine.py, test_mvd_real_apptainer_path.py, test_build_sif_real.py).
  gui/                 Playwright browser tests; plus headless Streamlit AppTest suites in tests/unit/test_gui_*.py.
  fixtures/            spec01.json vectors, scale_state.py benchmark seeder, and committed 24-cell tiny.h5mu + toy model store.
```

### Key Architectural & CI Gate Tests

| Test File | Invariant Enforced |
|---|---|
| `test_import_boundaries.py`, `test_app_layer_boundaries.py` | Presentation (`cli`, `gui_v2`) imports **only** `multiverse.app`; `multiverse.app` never imports `streamlit`/`argparse`/`rich`; kernel and `apptainer` never cross-import. |
| `test_app_compose.py` | Kernels and executors are constructed in **one** composition root: `multiverse.app.compose.build_kernel`. |
| `test_sqlite_writer_isolation.py` | Raw SQL write statements appear **only** in the rebuildable index modules (`multiverse/index/`, `index_projection.py`). |
| `test_canonical_spec01.py` | Byte-for-byte conformance with `spec/SPEC-01` (RFC 8785 JCS, lexeme decimals, digests, HKDF decimal-string seed tables) against `spec/fixtures/spec01.json`. |
| `test_contract_v2.py` | `model_run_layout` conformance with `SPEC-02`: read-only inputs, no unlisted mounts, held-out references never mounted in model runs, host-path-free `job_spec.json`. |
| `test_apptainer_local_engine.py`, `test_doctor_apptainer.py` | `LocalApptainerEngine` detached wrapper, crash recovery via `<state>/apptainer/runs/`, digest-keyed SIF cache, and enforceability probes. |
| `test_dual_digest_manifest.py`, `test_verify_bundle.py` | Dual-digest invariant (`built_from == source_digest`), noun grades (1–6), claim boundary, and standalone `multiverse verify` tamper detection. |
| `test_local_vs_scheduler_equivalence.py` | Frozen HPC jobs (`freeze() -> run-local`) produce identical `payload_digest` across `LocalAdapter`, `LocalBatchAdapter`, and `SlurmAdapter`. |
| `test_metric_plan.py`, `test_report.py` | Honest `N/A` gating when `.obs` keys lack $\ge 2$ groups; replicate `mean ± SD`, `n=1` stamping, and Holm-corrected exact permutation tests. |
| `test_docs_commands.py` | **Docs-as-tests**: every `multiverse ...` CLI invocation in `README.md` and `docs/**/*.md` (excluding historical ADRs) must name a real command and real flags from `cli_surface.json`. |

---

## Core Platform Invariants to Preserve

| Boundary | Rule |
|---|---|
| **Catalog vs. Run Index** | Dataset and model bindings live exclusively in the hash-chained catalog log (`<state_root>/catalog/events.jsonl`, written via `multiverse/catalog/register.py`). Run listings live in the rebuildable SQLite projection (`<state_root>/kernel/multiverse_state.db`). Never merge them or add dual-write SQLite registries. |
| **Contract v2 Container Layout** | Configure mounts and `MVR_*` env exclusively through `multiverse.contract.layout.model_run_layout` so Docker and Apptainer never diverge. |
| **Single OCI Source (`ADR 0002`)** | Never treat SIF file bytes (`sif_digest`) as a cross-rebuild reproducibility key; `sif_digest` is a runtime witness whose `built_from` points to the source OCI digest. Never allow Apptainer to pull unpinned mutable tags. |
| **Frozen Scheduled Jobs** | Never resolve tags, re-probe capabilities, or derive seeds inside a scheduled compute allocation (`run-local`). All decisions belong in `multiverse.app.frozen.freeze()` on the submitting host. |
| **Honest Enforceability** | Never silently drop an unenforceable isolation flag under Apptainer; probe it (`apptainer/probe.py`), refuse under `--strict`, and stamp `runtime_environment.enforced` in degraded mode. |
| **Immutable Bundles & Tombstones** | Promoted bundles (`<job_folder>/attempt-<id12>/`) are never overwritten or mutated by evaluation. Hiding a run uses the journaled `tombstone_run` kernel verb, never raw SQL `DELETE`. |

---

## Style & Release Gates

- Target Python 3.11+ with strict Pydantic v2 models (`extra="forbid"`) at manifest and API boundaries.
- Container code inside `store/models/<slug>/container/` must import only `multiverse.worker` and the model's own environment—never host orchestrator packages.
- When adding or modifying CLI commands or flags, regenerate/update `tests/characterization/cli_surface.json` and ensure `test_docs_commands.py` passes.
- See `RELEASING.md` and `scripts/release/` (`check_docker_golden_path.sh`, `check_cross_engine.sh`, `check_slurm_equivalence.sh`) for pre-release verification lanes across Docker, Apptainer, and Slurm.
