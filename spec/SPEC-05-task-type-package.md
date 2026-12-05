# SPEC-05 — Task-Type Package (DRAFT, not implemented)

**Status:** Draft 0.0 — **design input, not implemented.** The design partner
(`design/DESIGN-PARTNER.md`) is expected to change it; it is written down now so
that partner work starts from an explicit proposal. Architecture v6 §7.

## 1. Principle

Everything a second implementation must *check* is data; everything that
*computes* is a pinned container.

## 2. Contents (proposed)

A versioned artifact (an OCI artifact; its digest is the task-type noun of SPEC-01):

- `input_schema`, `prediction_schema` — JSON Schema over a Parquet/Arrow prediction
  table keyed by the canonical instance id (SPEC-01 §5.1); large payloads as
  content-addressed side objects referenced by a digest column.
- `reference_channel` — `labels` | `targets` | `none` (unsupervised); sealed
  structurally (SPEC-02 §1: never mounted into a model run).
- `partitions` — `train+eval` | `eval-only` | `transductive`; decides whether
  `/input/train/` is present (SPEC-02).
- `split_kinds` — allowed `split_kind` values (decidable enum check).
- `evaluator` — pinned container identity + determinism flag
  (`deterministic` | `nondeterministic`); `validator` — optional pinned container.
- `metrics` — per metric: `decomposable` (per-instance table) or `aggregate_only`,
  default tolerance with rationale.
- `determinism_irrelevant_hyperparameters` — opt-out list (shape-determining fields
  can never be listed).
- `require_complete_predictions` — default `true`.

## 3. Versioning

Prediction-schema changes are major; tolerance/metadata changes minor. A changed
evaluator is a new package version, so comparability breaks legibly (SPEC-04).

## 4. Open questions for the design partner

1. Does a per-instance Parquet table fit their outputs (images? sequences)?
2. Is the instance id naturally composite for them?
3. What does their reference look like, and who holds it?
