"""Evaluation and maintenance services (APP-LAYER-REDESIGN §3.5).

``record_launch`` writes the launch cohort for a run made by the new
``multiverse run`` (previously only the GUI wrote cohorts, so CLI runs could
not be evaluated or reported). It reuses the existing cohort format, so the
evaluator reads it unchanged. ``EvaluationService`` and
``MaintenanceService`` are the thin app-layer entry points the GUI and CLI
share.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..evaluation.cohort import (build_cohort, cohort_path, make_launch_id, make_member_id,
                                 multiverse_root, update_cohort_artifact_dirs,
                                 update_cohort_submitted, write_cohort, write_latest_launch)
from .plan import Plan


def record_launch(plan: Plan, *, output: Path, manifest_text: str,
                  snapshots: List[Dict[str, Any]], manifest_path: str = "") -> Optional[str]:
    """Write cohort.json + latest_launch.json for the plain (non-sweep) jobs run."""
    by_job = {(s.get("options") or {}).get("spec01_job_id"): s for s in snapshots}
    jobs, submitted = [], []
    for job in plan.jobs:
        snap = by_job.get(job.job_id)
        if job.sweep or snap is None:
            continue
        entry = {
            "name": job.name, "dataset_slug": job.dataset.slug, "dataset_name": job.dataset.slug,
            "dataset_path": job.dataset.path, "model_slug": job.model.slug,
            "model_version": job.model.version, "model_params": job.params_runtime,
            "batch_key": job.dataset.batch_key or "batch",
            "cell_type_key": job.dataset.cell_type_key or "cell_type",
            "metrics": job.metrics or {}, "spec01_job_id": job.job_id,
            "_logical_run_id": snap.get("logical_run_id") or "",
        }
        submitted.append({"member_id": make_member_id(entry, len(jobs)),
                          "attempt_id": snap["physical_attempt_id"],
                          "logical_run_id": entry["_logical_run_id"], "job_name": job.name})
        jobs.append(entry)
    if not jobs:
        return None
    created = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    launch = make_launch_id(manifest_hash=plan.manifest_digest.split(":", 1)[-1],
                            backend=plan.backend, seed=plan.global_seed, created_at=created)
    cohort = build_cohort(launch_id=launch, manifest_hash=plan.manifest_digest,
                          manifest_path=manifest_path, output_dir=str(output),
                          experiment_name=plan.experiment, seed=plan.global_seed,
                          backend=plan.backend, pending_jobs=jobs, created_at=created)
    write_cohort(output_dir=Path(output), launch_id=launch, cohort=cohort,
                 manifest_text=manifest_text or None)
    write_latest_launch(output_dir=Path(output), launch_id=launch, created_at=created)
    update_cohort_submitted(output_dir=Path(output), launch_id=launch, submitted_runs=submitted)
    update_cohort_artifact_dirs(output_dir=Path(output), launch_id=launch,
                                completed_snapshots=[s for s in snapshots
                                                     if s.get("primary_state") == "ARTIFACT_SUCCESS"])
    return launch


def latest_cohort(output: Path) -> Path:
    import json

    latest = multiverse_root(Path(output)) / "latest_launch.json"
    if not latest.exists():
        raise FileNotFoundError(f"no launch recorded under {output}")
    return cohort_path(Path(output), json.loads(latest.read_text())["launch_id"])


@dataclass
class EvaluationService:
    def evaluate(self, *, cohort: Optional[Path] = None, output: Optional[Path] = None,
                 **kwargs: Any) -> int:
        from ..evaluation.docker_runner import run_cohort_evaluation

        if cohort is None:
            if output is None:
                raise ValueError("give a cohort or the run's output directory")
            cohort = latest_cohort(output)
        return run_cohort_evaluation(Path(cohort), **kwargs)


@dataclass
class MaintenanceService:
    state_root: Path

    def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild the index from the journal + bundles (no daemon may hold it)."""
        from ..index import open_index, rebuild_index
        from ..index.sqlite_index import INDEX_FILENAME
        from ..promotion import StoreLayout

        root = Path(self.state_root)
        index = open_index(root / INDEX_FILENAME)
        try:
            result = rebuild_index(index=index, state_root=root,
                                   store=StoreLayout(root=root / "store").ensure())
        finally:
            index.close()
        return result.summary_dict()
