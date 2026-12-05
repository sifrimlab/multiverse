"""SweepService: Optuna studies whose trials are ordinary planned jobs.

Each trial is a PlannedJob derived from the sweep job: sampled values merged
into the parameters, typed by the model schema, and given its own SPEC-01 job
id and seeds — so a trial is identified exactly like any other run.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List

from .. import sweep as optuna_sweep
from ..canonical import canonical_decimal, derive_seeds
from .plan import Plan, PlannedJob, identify, type_params, with_defaults

RunOne = Callable[[PlannedJob], Dict[str, Any]]


def trial_job(job: PlannedJob, plan: Plan, sampled: Dict[str, Any], number: int) -> PlannedJob:
    # Optuna hands back binary floats; record their exact repr as the decimal.
    raw = {**job.params_identity,
           **{k: canonical_decimal(repr(v)) if isinstance(v, float) else v for k, v in sampled.items()}}
    ident, runtime, errors = type_params(raw, job.model.hyperparameter_types, "sweep")
    if errors:
        raise ValueError("; ".join(e.message for e in errors))
    jid, grade = identify(job.dataset, job.model, ident, job.replicate_index, job.assets)
    return replace(job, name=f"{job.name}_trial{number}", params_identity=ident,
                   params_runtime=with_defaults(runtime, job.model), job_id=jid, grade=grade,
                   seeds=derive_seeds(plan.global_seed, jid), sweep=None)


def run_sweep(job: PlannedJob, plan: Plan, *, run_one: RunOne, state_root: Path) -> Dict[str, Any]:
    s = job.sweep or {}
    study = {
        "search_space": s["space"], "optimize_metric": s["metric"],
        "direction": s.get("direction", "maximize"), "n_trials": s.get("n_trials", 10),
        "study_storage": s.get("storage") or f"sqlite:///{Path(state_root) / 'optuna.db'}",
        "study_name": f"{plan.experiment}_{job.name}",
    }
    return optuna_sweep.run_sweep(
        study, state_root=state_root,
        run_trial=lambda _base, sampled, n: run_one(trial_job(job, plan, sampled, n)),
    )


def run_sweeps_via_daemon(plan: Plan, *, connect, state_root: Path, strict: bool,
                          manifest_text: str = "", poll_seconds: float = 1.0) -> List[Dict[str, Any]]:
    """Drive each sweep job's Optuna study from this process; every trial runs
    in the daemon as an ordinary identified job. The study lives in Optuna's
    SQLite storage, so an interrupted driver resumes it (load_if_exists)."""
    import asyncio
    from dataclasses import replace as _replace

    from .runs import RunService

    terminal = {"ARTIFACT_SUCCESS", "FAILED", "CANCELLED", "RECOVERY_PENDING"}
    Path(state_root).mkdir(parents=True, exist_ok=True)

    async def submit_and_wait(trial: PlannedJob) -> Dict[str, Any]:
        client = await connect()
        try:
            svc = RunService(client, state_root)
            [attempt] = await svc.submit_plan(_replace(plan, jobs=(trial,)), strict=strict,
                                              manifest_text=manifest_text)
            while True:
                snap = await client.query_run(physical_attempt_id=attempt)
                if snap["primary_state"] in terminal:
                    return snap
                await asyncio.sleep(poll_seconds)
        finally:
            await client.close()

    return [run_sweep(job, plan, run_one=lambda t: asyncio.run(submit_and_wait(t)),
                      state_root=state_root) | {"job": job.name}
            for job in plan.jobs if job.sweep]
