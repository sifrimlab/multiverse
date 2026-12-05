# ADR 0003 — The application layer is replaced, not refactored; legacy is frozen

**Status:** Accepted
**Date:** 2026-11-03
**Supersedes:** strategy decision S2 ("freeze and delete legacy")
**Related:** `design/APP-LAYER-REDESIGN.md`, `design/DEVELOPMENT-STRATEGY.md` §4 S2

## Decision

1. The mvd kernel, journal, index, broker, promotion saga, artifact model, gc,
   doctor and the Optuna/MLflow integrations are the canonical core and are kept.
2. Everything between the user and the kernel is rebuilt greenfield as
   `multiverse.app` (application services). The CLI and GUI become thin adapters
   over those services; the kernel is reached only through its client protocol.
3. Kernels and executors are constructed in exactly one place:
   `multiverse.app.compose.build_kernel` (enforced by
   `tests/unit/test_app_compose.py`).
4. **Legacy freeze, effective now.** No new features in these modules; only
   bug fixes needed to keep users working until their replacement lands:

   | Legacy module | Replaced by | Deleted at |
   |---|---|---|
   | `multiverse/runner/cli.py`, `runner/mvd_entrypoint.py`, `runner/mvd_inprocess.py`, `simple/` runner | `multiverse.app` services + new CLI tree | after the new Slurm path passes the equivalence check (superseded by ADR 0004 Q7) |
   | extra entry scripts (`multiverse-cli`, `multiverse-evaluate`) | `multiverse` subcommands | R4 |
   | `multiverse/gui.py` | GUI v2 over `multiverse.app` | R5 (GUI cutover) |
   | `registry_db.py`, `registry.py`, legacy `runs`/`run_metrics` tables | catalog event log + projection; `multiverse migrate` | R6 |
   | `asset_registry.py` (as a DB) | catalog event log | R6 |

5. `multiverse.app` must never import the legacy modules above, nor
   `streamlit`, `argparse` or `rich` (enforced by
   `tests/unit/test_app_layer_boundaries.py`).

6. The kernel gains an eighth verb, `tombstone_run`: a journaled event that hides
   a terminal run from listings and survives `rebuild-index`. It replaces the
   GUI's direct deletion from the index (a rebuildable projection).

## Consequences

- Every user capability listed in `design/APP-LAYER-REDESIGN.md` §4 must have a
  characterization test before its legacy implementation is deleted (R0).
- Old command names stay as deprecation aliases for one release after R4.
