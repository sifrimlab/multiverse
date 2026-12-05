# Design partner #2 — what we need them to bring

**Why:** the contract v2 path table (SPEC-02) is provisional until a model whose task is
*not* "embed a multimodal matrix" has been wrapped against it (DEVELOPMENT-STRATEGY M2,
ADR 0004 Q2). The partner is an **input to the freeze decision**, so they start before
the end of M4, not after 1.0.

## Profile
- A task with a **different output shape**: ideally supervised, with per-instance
  labels or predictions (e.g. tabular or imaging classification), from a neighbouring
  group (KU Leuven / VIB).
- Willing to wrap one real model with `multiverse model wrap` / `multiverse dev` and log
  every point of friction.

## What their model must exercise (untouched by the seven built-in models)
1. **Sealed reference channel** — evaluation labels mounted only into evaluation runs
   (`/input/reference`), never into the model container.
2. **Conditional training partition** — `/input/train/` present only when the task type
   declares one.
3. **Instance-id key** — predictions keyed by a canonical instance id, not row order.
4. *Bonus:* an **inference-only** variant (pretrained weights via `/input/assets/`, no
   training) to cover the `eval-only` partition set.

## Exit
Their model passes `multiverse dev --run`, runs end-to-end, and either fits SPEC-02
unchanged (freeze as `v2-frozen`) or yields a concrete list of additive changes / a v3
plan. Decision recorded as a new ADR. **Deadline: end of M4.**
