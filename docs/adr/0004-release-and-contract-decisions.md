# ADR 0004 — Seed format, contract freeze, runner transition, release gates

**Status:** Accepted
**Date:** 2026-11-03
**Supersedes:** the deletion timing in ADR 0003 §4 (first row)

| # | Decision | Rests on |
|---|---|---|
| Q1 | Every job-spec seed is a canonical decimal string of an unsigned integer; readers parse exactly, never via float; JSON-number seeds are rejected (SPEC-01 erratum E1, negative fixtures). | E1 is §2.3 applied, not an exception: out-of-safe-range integers are decimal-typed, and one representation for all seeds keeps types independent of values. |
| Q2 | Contract v2 stays **provisional**: images declare `contract_status: v2-provisional` (a separate key; `contract:` is the legacy path object); later changes are additive or ship with a degraded-mode shim; decide freeze-vs-v3 by **end of M4**. Partner profile: `design/DESIGN-PARTNER.md`. | The gate exists because paths cannot change after wrappers ship; "provisional" needs a marker and a deadline or it silently becomes frozen. |
| Q3 | The previous runner keeps its 256 MiB admission reservation; it warns when a local job declares more, and the GUI preview says which runner it models. | The escape hatch must behave exactly as before and is being deleted; honesty is served by visibility, not by changing it. Slurm allocates via `--mem`. |
| Q4 | Hidden runs do not count as completed; `--skip-completed` re-runs them and says how many. Hiding means "not acceptable as my result". | Enables hide-then-resume for a known-bad success; skipping an invisible result would violate "absence is always visible". |
| Q5 | Deterministic job folder `<exp>_<ds>_<model>_<jobid12>/` with a unique, immutable bundle per attempt `attempt-<id12>/`; submissions carry a per-call idempotency key. | Q4's re-run (and nondeterministic re-draws) produce a second bundle for one job; promotion is atomic and bundles immutable, and the architecture already maps one input key to a list of bundles. |
| Q6 | Validation order Docker → Apptainer → Slurm. Docker golden path blocks v0.3.0; Docker + Apptainer run nightly on GitHub-hosted runners; Slurm equivalence is a scripted manual check per release by the allocation holder. | The cutover changes the default runner and layout for every user; cluster policy rules out a persistent CI runner on a login node. |
| Q7 | Tag `v0.2.0` at `354d901` (M0 exit criteria verified there: 790 passed), never at the merged head; head carries `0.3.0.dev0`. The previous runner is deleted when the Slurm equivalence check passes, not after a fixed number of releases. Authors and licence: deferred. | A tag must describe a state that existed; the previous runner is still the Slurm path. |
