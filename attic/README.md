# attic — quarantined, untested code (reading material only)

Per `design/APPTAINER-ROLLOUT-PLAN-v2.md` §0.2 these files are kept only so the
replacement diff is legible. Nothing imports them; they are not packaged.
Delete each once its replacement has shipped a release.

| File | Replaced by |
|---|---|
| `apptainer/engine.py` (`RealApptainerEngine`) | `multiverse/apptainer/engine.py` (`LocalApptainerEngine`) |
| `apptainer/state.py` (per-run sidecar) | `multiverse/apptainer/registry.py` (engine-global registry) |
| `apptainer/images.py` (tag/daemon/SIF classification) | `multiverse/apptainer/images.py` (pull-by-digest only) |

`multiverse/mvd/slurm_executor.py` and `multiverse/slurm/` were deleted in 0.3.0
(the scheduler adapters in `multiverse/scheduler` replaced them; see git history).
`multiverse/doctor/slurm_probe.py` stays: `multiverse doctor --deep-slurm` uses it.
