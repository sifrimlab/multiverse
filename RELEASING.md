# Releasing multiverse

Decisions: `docs/adr/0004-release-and-contract-decisions.md`.

## Release gates

| Check | Blocks | Who / where | How |
|---|---|---|---|
| CI (unit + integration + characterization, fake engines) | every release | GitHub Actions, every PR | `.github/workflows/tests.yml` |
| **Docker golden path** | **v0.3.0** (cutover) | anyone with a Docker workstation, ~1 afternoon | `scripts/release/check_docker_golden_path.sh DATA.h5mu [model]` |
| Real Docker + Apptainer integration | removing `--experimental` from `--backend apptainer` | GitHub-hosted runners, nightly | `.github/workflows/nightly.yml` |
| Cross-engine equivalence (Docker vs Apptainer payload digests) | removing `--experimental` from `--backend apptainer` | nightly, Apptainer lane | `scripts/release/check_cross_engine.sh DATA.h5mu MODEL_DIR` |
| Slurm equivalence (local vs Slurm payload digests) | M3 exit; **deleting the previous runner** | whoever holds the cluster allocation, once per release | `scripts/release/check_slurm_equivalence.sh MANIFEST WORKDIR --partition … --account …` |

The Docker check exercises an image built *before* the cutover where one exists:
the claim under test is that existing images run the contract-v2 layout unchanged.

## Evidence log

- 2026-11-27, dev container (not a workstation), fixture store (`tiny.h5mu`,
  `toy` built fresh, so the "pre-cutover image" claim is **not** covered):
  Docker golden path OK (contract v2, promoted, verified, dataset grade 6);
  real Docker integration tests 8/8; real Apptainer 1.3.6 integration tests
  3 passed / 1 skipped by design (rootless user-namespace mode); cross-engine
  payload `9842d6e7…` identical on Docker and Apptainer; daemon-driven sweep
  (2 trials) OK. The v0.3.0 gate still wants the golden path with a built-in
  model image built before the cutover.
- 2026-12-02, **Slurm equivalence — PASS**. VSC wICE (multi-cluster site:
  `--clusters wice`), partition `dedicated_big_gpu` (CPU-only requests), driver
  and local reference half inside an interactive allocation on the same
  partition. Apptainer 1.4.4, non-setuid install → user-namespace mode
  (`setuid=False` in the bundle); works on compute nodes **without** `--userns`;
  enforced facts recorded as `mem_limit=False`, `network_isolation=False`
  (degraded). Fixture `tiny.h5mu` + `toy` SIF built from
  `tests/fixtures/store/models/toy/container/Apptainer.def` (no `built_from`,
  so `--accept-degraded`). `check_slurm_equivalence.sh`: 2 jobs (1 job ×
  replicates 2), local-batch vs Slurm payload `918e9e4b…` on all four bundles
  (the toy SVD ignores the seed, so replicates agree too). Scheduled sweep
  (`hpc submit --experimental`, `n_trials: 2`, `n_components` int 2–5,
  `model_metrics.explained`): completed; trials `n_components=2` (0.2796) and
  `4` (0.4176, best), one Slurm job each. Two earlier attempts sampled the same
  value twice; the repeated trial reused the first trial's job (same job id, by
  design) instead of submitting again. Bundles stamped `…-dirty` (unrelated
  local edits in the checkout).

## Tags

- `v0.2.0` — the M0 baseline, tagged at the commit where M0's exit criteria held
  (`354d901`, "M0/R0: ADRs, changelog, citation, legacy freeze gate,
  characterization"). Tag it, never the merged head.
- `v0.3.0` — M1/M2 + the CLI cutover; waits for the Docker golden path.
- Between tags `pyproject.toml` carries a `.devN` version so bundles never claim a
  release they did not come from.

```bash
git tag -a v0.2.0 354d901 -m "v0.2.0 — M0 trustworthy baseline"
```

```bash
git push origin v0.2.0
```

## Previous runner removal

Done in 0.3.0, after the Slurm equivalence check passed (2026-12-02): `runner/`
(run path, `mvd_entrypoint`, `mvd_inprocess`, `resume`, `tuner`), `simple/`,
GUI v1, `slurm-submit`, the kernel Slurm executor and `multiverse/slurm/`.
Each capability was re-pinned on its replacement first
(`tests/characterization/PARITY.md`).
