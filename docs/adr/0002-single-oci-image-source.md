# ADR 0002 — One image source of truth: the OCI digest

**Status:** Accepted
**Date:** 2026-11-03
**Supersedes:** none
**Related:** `design/DEVELOPMENT-STRATEGY.md` §4 S1, `design/APPTAINER-ROLLOUT-PLAN-v2.md` §5.1

## Decision

Every model image derives from exactly one **OCI manifest digest**.

- Docker runs the OCI image by digest.
- Apptainer runs a SIF **materialized from that same digest**
  (`docker://<name>@sha256:<digest>`). The SIF cache is keyed by the source OCI
  digest; the SIF's own sha256 is a *runtime witness* recorded in the bundle,
  never a reproducibility key.
- The bundle's runtime identity carries `built_from = <source OCI digest>`; the
  dual-digest check at promotion compares it against the source identity.

## Consequences

- Per-model `Singularity.def` files with floating bases (`From: ubuntu:22.04`)
  are **not** the canonical path. They are either generated
  (`Bootstrap: docker` / `From: <name>@sha256:<digest>`) or used only as a
  stamped degraded binding (`--set-sif-path`, `--accept-degraded`).
- `make build-sif` is redefined as "materialize a SIF from a pinned digest"
  (M1).
- Tests assert *derivation from a pinned digest*, not the existence of a `.def`
  file.
- A Docker bundle and an Apptainer bundle of the same model are provably the same
  model because both point at one source digest.
