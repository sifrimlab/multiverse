# SPEC-02 — Container I/O Contract (contract v2)

**Status:** Draft 0.1 — path table **provisional** for contract major version 2 (ADR 0004 Q2)
**Depends on:** SPEC-01 · **Implements:** architecture v6 §4, DEVELOPMENT-STRATEGY M2

Key words per RFC 2119/8174 when uppercase.

> **Provisional until the design-partner gate passes.** Images built against this
> table MUST declare `contract_status: v2-provisional` in `model.yaml`; the marker
> travels into the catalog and into every bundle (`runtime_environment.contract.status`),
> so all affected images and results can be found if the table changes. A change made
> after the partner's model is wrapped MUST be additive where possible; otherwise it
> ships with a compatibility shim that runs `v2-provisional` images in stamped
> degraded mode (the v1 pattern, §5). **Deadline:** if no design partner has wrapped a
> model by the end of M4, an explicit decision is recorded between freezing as-is
> (`v2-frozen`) and planning contract v3. See `design/DESIGN-PARTNER.md`.

Contract paths are the one surface that cannot change after images and wrappers
ship. Every path a container may touch is listed here; **anything not listed is
forbidden**. A container declares the contract it targets with
`contract_version` (semver; the **major** selects the layout).

---

## 1. Model run (`run_kind: model`)

| Path | Mode | Presence | Content |
|---|---|---|---|
| `/run/job_spec.json` | read-only | always | Resolved job spec (§3). Machine-written input; never under `/output`. |
| `/input/assets/<name>` | read-only | iff the job spec lists asset `<name>` | Content-addressed weights / tokenizers / config blobs. The only legal source of pretrained state (no runtime hub fetch in strict mode). |
| `/input/train/` | read-only | iff the task type declares a training partition | Training features and, for supervised task types, references. |
| `/input/eval/` | read-only | always | Evaluation-partition **features only**. For the implicit embedding task type: `/input/eval/data.h5mu`. |
| `/output/<predictions>` | write | always | Task-type prediction artifact. Implicit embedding task type: `/output/embeddings.h5` (dataset `latent`, rows in `obs` order). |
| `/output/telemetry.json` | write | optional | Self-reported training telemetry. **Never** a comparable result. |
| `/output/checkpoint/` | write | always mounted | Opt-in checkpoints; MUST be written temp-file + rename (`multiverse.worker.save_checkpoint`). Bound from the attempt's run directory, so checkpoints are **never part of a bundle**; a `--failed-only` re-run is seeded with the last failed attempt's checkpoints and its job spec carries `resume: {from_attempt}`. |
| `/output/run.log` | write | recommended | Structured log. |

The evaluation-partition **reference** (labels, targets, held-out metadata)
MUST NOT be mounted into a model container under any path.

Transitional (contract 2.x only): `/output/metrics.json` and `/output/umap.png`
remain accepted as optional outputs; `metrics.json` is telemetry, not a result.

## 2. Evaluation run (`run_kind: eval`) and validator

| Path | Mode | Role | Content |
|---|---|---|---|
| `/run/job_spec.json` | read-only | eval, validator | Resolved spec. |
| `/input/predictions` | read-only | eval, validator | The prediction artifact being scored / checked (by digest). |
| `/input/reference` | read-only | eval only | Reference artifact. Mounted **only** into evaluator containers. |
| `/output/scores/per_instance` | write | eval | Per-instance score table keyed by instance id (absent/coarsened only as SPEC'd for `held` references). |
| `/output/scores/aggregate.json` | write | eval | Aggregate metrics. |
| `/output/verdict.json` | write | validator | Pass/fail + per-instance failure records. No other writes; network always disabled. |

## 3. Resolved job spec (`/run/job_spec.json`)

Identity-bearing per SPEC-01 §9 (with erratum E1). REQUIRED fields:
`contract_version`, `model_name`, `model_version`, `hyperparameters`,
`replicate_index`, `seeds` (table of SPEC-01 §8 consumers, decimal strings),
`assets` (list of `{name, digest}` sorted by name; may be empty).
OPTIONAL: `job_id`, `seed` (integer, the `numpy` seed, for SDK convenience),
`dataset_slug`, `batch_key`, `cell_type_key`, `preprocessing`.

It MUST NOT contain host paths, wall-clock times, or the hardware class.

## 4. Environment

The executor is the sole source of container environment.

| Variable | Value |
|---|---|
| `MVR_CONTRACT_VERSION` | `2` |
| `MVR_JOB_SPEC_PATH` | `/run/job_spec.json` |
| `MVR_INPUT_DATA_PATH` | `/input/eval/data.h5mu` (implicit embedding task type) |
| `MVR_ASSETS_DIR` | `/input/assets` |
| `MVR_CHECKPOINT_DIR` | `/output/checkpoint` |
| `MVR_OUTPUT_DIR` | `/output` |
| `TZ` / `LC_ALL` | `UTC` / `C.UTF-8` |
| `PYTHONHASHSEED` | SPEC-01 `pythonhashseed` seed, set before interpreter start |

## 5. Contract v1 compatibility (normative)

An image declaring contract major 1 runs with the v1 layout
(`/input/data.h5mu`, `/output/job_spec.json`). Such a run is **degraded**: strict
mode refuses it, and the bundle records `mv_contract_version` 1 and
`runtime_environment.contract.layout = "v1-compat"`.

## 6. Conformance

`tests/unit/test_contract_v2.py` checks the reference implementation against this
table: no unlisted mount, read-only inputs, reference never mounted in a model
run, job spec free of host paths.
