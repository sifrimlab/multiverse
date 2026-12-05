"""ScheduledRunService: freeze a plan's jobs and submit them through an adapter.

Each job gets its own allocation workspace and state root. Handles are
persisted in ``<workdir>/handles.json`` so ``collect`` works from a later
process (the submitting terminal may be long gone).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..scheduler import (Handle, LocalAdapter, LocalBatchAdapter, ResourceSpec,
                         SchedulerAdapter, SlurmAdapter)
from ..artifact import BootContext
from ..broker import HostMetrics, InMemoryHostObserver, ResourceBroker
from ..broker.broker import reconstruct_ledger_from_journal
from ..broker.observer import ResourceRequest
from ..journal import JournalLayout, JournalReader, JournalWriter
from ..version import PLATFORM_VERSION
from .admission import parse_mem
from .frozen import collect, freeze, submit_frozen, write_frozen
from .plan import Plan


class BudgetExhausted(ValueError):
    """More jobs than the in-flight dispatch budget allows right now."""


def _broker(workdir: Path, max_inflight: int):
    """Submission ledger for one workdir: grants are journaled *before* submit
    (APPTAINER-ROLLOUT-PLAN-v2 §8), and the ledger is rebuilt from the journal."""
    layout = JournalLayout.at(Path(workdir) / "journal").ensure()
    records = JournalReader(layout).replay().records
    writer = JournalWriter(layout, boot_id=BootContext.new(mvd_version=PLATFORM_VERSION).boot_id)
    broker = ResourceBroker(
        observer=InMemoryHostObserver(HostMetrics(ram_free_bytes=1, ram_total_bytes=1)),
        journal=writer, max_inflight_dispatches=max_inflight,
        ledger=reconstruct_ledger_from_journal(records),
    )
    return broker, writer

ADAPTERS = {"local": LocalAdapter, "local-batch": LocalBatchAdapter, "slurm": SlurmAdapter}


def adapter_for(name: str) -> SchedulerAdapter:
    return ADAPTERS[name]()


_SLURM_INT = ("time_minutes", "mem_gb", "cpus_per_task", "gpus")
_SLURM_STR = ("partition", "account", "qos", "clusters")


def job_resources(base: ResourceSpec, job) -> ResourceSpec:
    """Scheduler resources for one job: the CLI flags are defaults, the
    manifest's ``slurm:`` block (global, then per-job — ``PlannedJob.slurm``
    is already merged) overrides them key by key, and ``gpu: true`` asks for
    at least one GPU. Raises ``ValueError`` on an unknown key or a value that
    is not a whole number, before anything is submitted."""
    from dataclasses import replace

    block = dict(job.slurm or {})
    unknown = sorted(set(block) - set(_SLURM_INT) - set(_SLURM_STR) - {"extra_directives"})
    if unknown:
        raise ValueError(f"job {job.name}: unknown slurm key(s) {', '.join(unknown)}")
    over: Dict[str, Any] = {}
    for key in _SLURM_INT:
        if key in block and block[key] is not None:
            val = block[key]
            ok = not isinstance(val, bool) and (
                isinstance(val, int) or (isinstance(val, str) and val.strip().isdigit()))
            if not ok:
                raise ValueError(f"job {job.name}: slurm.{key} must be a whole number, got {val!r}")
            over[key] = int(val)
    for key in _SLURM_STR:
        if block.get(key) is not None:
            over[key] = str(block[key])
    if block.get("extra_directives"):
        over["extra_directives"] = tuple(str(x) for x in block["extra_directives"])
    spec = replace(base, **over)
    if job.gpu and not spec.gpus:
        spec = replace(spec, gpus=1)
    return spec


def submit_plan(plan: Plan, *, adapter: SchedulerAdapter, workdir: Path, login_state: Path,
                accept_degraded: bool, resources: ResourceSpec = ResourceSpec(),
                binary: str = "apptainer", stage_dir: str = None, manifest_text: str = "",
                max_inflight: int = 100) -> List[Handle]:
    if not plan.ok:
        raise ValueError("plan has errors")
    workdir = Path(workdir)
    if not accept_degraded:
        weak = [j.name for j in plan.jobs if not j.strict_acceptable]
        if weak:
            raise ValueError(f"strict mode refuses {', '.join(weak)} (degraded nouns or contract v1)")
    sweeps = [j.name for j in plan.jobs if j.sweep]
    if sweeps:
        raise ValueError(f"sweep job(s) {', '.join(sweeps)} need a study driver: "
                         "use run_sweeps_scheduled (`multiverse hpc submit` does this)")
    per_job = {j.name: job_resources(resources, j) for j in plan.jobs}  # validate all first
    handles_file = workdir / "handles.json"
    already = ({Path(r["workspace"]).name for r in json.loads(handles_file.read_text())}
               if handles_file.exists() else set())
    broker, writer = _broker(workdir, max_inflight)
    handles: List[Handle] = []
    try:
        for job in plan.jobs:
            ws = workdir / workspace_name(job)
            if ws.name in already:
                continue  # submitted earlier into this workdir: resume, never duplicate
            res = per_job[job.name]
            mem = parse_mem(job.mem_limit) if job.mem_limit else (res.mem_gb or 0) * 1024**3
            decision = broker.admit(physical_attempt_id=ws.name,
                                    request=ResourceRequest(ram_bytes=int(mem)))
            if not decision.admitted:
                raise BudgetExhausted(
                    f"{decision.detail}; submitted {len(handles)} of {len(plan.jobs)} job(s) — "
                    "collect finished ones, then submit again")
            frozen = write_frozen(
                freeze(job, plan, state_root=login_state, accept_degraded=accept_degraded,
                       binary=binary, manifest_text=manifest_text),
                ws / "frozen.json",
            )
            try:
                handles.append(submit_frozen(adapter, frozen, ws, resources=res,
                                             binary=binary, stage_dir=stage_dir))
            except Exception:
                broker.release(ws.name, reason="submit_failed")
                raise
    finally:
        writer.close()
        _save_handles(workdir, handles)
    return handles


def workspace_name(job) -> str:
    """The job's directory in a workdir: stable, so a re-submit resumes."""
    return f"{job.index:04d}-{job.job_id[7:19]}"


def _save_handles(workdir: Path, new: List[Handle]) -> None:
    import os

    path = Path(workdir) / "handles.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows += [{**asdict(h), "workspace": str(h.workspace)} for h in new]
    # Atomic: the GUI reads this file while a sweep driver rewrites it.
    tmp = path.with_name(f".handles.{os.getpid()}.json")
    tmp.write_text(json.dumps(rows, indent=2))
    os.replace(tmp, path)


def collect_all(workdir: Path) -> List[Dict[str, Any]]:
    """Report every job; release the journaled reservation of finished ones."""
    rows = json.loads((Path(workdir) / "handles.json").read_text())
    out = []
    finished = []
    for r in rows:
        adapter = adapter_for(r["adapter"])
        handle = Handle(r["adapter"], r["id"], Path(r["workspace"]), r.get("cluster"))
        try:
            out.append({"handle": r, **collect(adapter, handle)})
            finished.append(Path(r["workspace"]).name)
        except RuntimeError as exc:  # still pending/running
            out.append({"handle": r, "pending": str(exc)})
    _release(workdir, finished)
    _backfill_cohort(workdir, out)
    return out


def _release(workdir: Path, names: List[str]) -> None:
    if names and (Path(workdir) / "journal").exists():
        broker, writer = _broker(workdir, 1)
        try:
            for name in names:
                broker.release(name, reason="collected")
        finally:
            writer.close()


def run_sweeps_scheduled(plan: Plan, *, adapter: SchedulerAdapter, workdir: Path,
                         poll_seconds: float = 30.0, sleep=None, **submit_kw) -> List[Dict[str, Any]]:
    """Drive each sweep's Optuna study from the login node; every trial is one
    frozen, scheduled job. Trials run one at a time (the study needs each
    result before sampling the next). The study and the handles live in
    ``workdir``, so an interrupted driver resumes the study (completed trials
    count). A trial whose job already exists in ``workdir`` (same params, same
    job id) is polled, never submitted twice."""
    import time
    from dataclasses import replace

    from .sweeps import run_sweep

    sleep = sleep or time.sleep
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    def run_one(trial) -> Dict[str, Any]:
        handles = submit_plan(replace(plan, jobs=(trial,)), adapter=adapter, workdir=workdir,
                              **submit_kw)
        if handles:
            handle = handles[0]
        else:  # resumed driver: this trial was submitted before
            ws = workspace_name(trial)
            r = next(r for r in json.loads((workdir / "handles.json").read_text())
                     if Path(r["workspace"]).name == ws)
            handle = Handle(r["adapter"], r["id"], Path(r["workspace"]), r.get("cluster"))
        while True:
            try:
                result = collect(adapter, handle)
                break
            except RuntimeError:  # still pending/running
                sleep(poll_seconds)
        _release(workdir, [handle.workspace.name])
        return result["snapshot"] or {"primary_state": "FAILED",
                                      "failure_reason": f"no result ({result['scheduler_state']})"}

    return [run_sweep(job, plan, run_one=run_one, state_root=workdir) | {"job": job.name}
            for job in plan.jobs if job.sweep]


def in_flight(workdir: Path) -> List[str]:
    """Reservations granted and not yet released (crash-safe: from the journal)."""
    layout = JournalLayout.at(Path(workdir) / "journal")
    if not layout.root.exists():
        return []
    return sorted(reconstruct_ledger_from_journal(JournalReader(layout).replay().records).by_attempt)


# --- the GUI's view of scheduled runs ----------------------------------------

WORKDIRS_NAME = "hpc-workdirs.json"


def record_workdir(state_root: Path, workdir: Path) -> None:
    """Remember a workdir submitted from ``state_root`` (the GUI lists them)."""
    from datetime import datetime, timezone

    path = Path(state_root) / WORKDIRS_NAME
    rows = workdirs(state_root)
    w = str(Path(workdir).resolve())
    if any(r["workdir"] == w for r in rows):
        return
    rows.append({"workdir": w,
                 "submitted_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def workdirs(state_root: Path) -> List[Dict[str, Any]]:
    try:
        rows = json.loads((Path(state_root) / WORKDIRS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [r for r in rows if isinstance(r, dict) and r.get("workdir")]


def _handles(workdir: Path) -> List[Dict[str, Any]]:
    path = Path(workdir) / "handles.json"
    return json.loads(path.read_text()) if path.exists() else []


def status(workdir: Path) -> List[Dict[str, Any]]:
    """Every job of a workdir, read-only (no reservation is released). A job
    with a result or an exit file is not polled, so finished workdirs cost no
    scheduler calls; the rest are polled once."""
    from ..scheduler import read_exit_file

    out = []
    for r in _handles(workdir):
        ws = Path(r["workspace"])
        try:
            opts = json.loads((ws / "frozen.json").read_text())["options"]
        except (OSError, ValueError, KeyError):
            opts = {}
        try:
            snap = json.loads((ws / "result.json").read_text())
        except (OSError, ValueError):
            snap = {}
        exit_code = read_exit_file(ws)
        if snap or exit_code is not None:
            sched = "FAILED" if exit_code not in (None, 0) else "DONE"
        else:
            try:
                sched = adapter_for(r["adapter"]).poll(
                    Handle(r["adapter"], r["id"], ws, r.get("cluster"))).value
            except Exception as exc:  # scheduler unreachable: say so, do not fail the view
                sched = f"unknown ({type(exc).__name__})"
        out.append({"workspace": ws.name, "id": r["id"], "scheduler": r["adapter"],
                    "dataset": opts.get("dataset_slug", ""), "model": opts.get("model_slug", ""),
                    "scheduler_state": sched, "exit_code": exit_code,
                    "primary_state": snap.get("primary_state") or "",
                    "artifact_dir": snap.get("artifact_dir") or "",
                    "failure_reason": snap.get("failure_reason") or "",
                    "snapshot": snap})
    return out


def cancel(workdir: Path, ids: List[str]) -> List[str]:
    """Cancel the named scheduler jobs of a workdir; returns the ids cancelled."""
    done = []
    for r in _handles(workdir):
        if r["id"] in ids:
            adapter_for(r["adapter"]).cancel(Handle(r["adapter"], r["id"], Path(r["workspace"]),
                                                    r.get("cluster")))
            done.append(r["id"])
    return done


def record_cohort(plan: Plan, workdir: Path, manifest_text: str) -> Optional[str]:
    """Make ``workdir`` a launch directory (Report can evaluate it, like
    ``multiverse run --output``). Members are keyed by their workspace
    name; :func:`collect_all` back-fills each bundle. A re-submit of the same
    plan keeps its launch; a different plan in the same workdir records a new
    launch, which becomes the latest."""
    from ..evaluation.cohort import load_latest_cohort
    from .evaluation import record_launch

    latest = load_latest_cohort(Path(workdir))
    if latest and latest.get("manifest_hash") == plan.manifest_digest:
        return None  # a re-submit of the same plan resumes its launch
    snaps = [{"options": {"spec01_job_id": j.job_id}, "physical_attempt_id": workspace_name(j),
              "logical_run_id": "", "primary_state": "PENDING"}
             for j in plan.jobs if not j.sweep]
    return record_launch(plan, output=Path(workdir), manifest_text=manifest_text,
                         snapshots=snaps) if snaps else None


def _backfill_cohort(workdir: Path, rows: List[Dict[str, Any]]) -> None:
    from ..evaluation.cohort import load_latest_cohort, update_cohort_artifact_dirs

    cohort = load_latest_cohort(Path(workdir))
    if not cohort:
        return
    done = [{**(r.get("snapshot") or {}),
             "physical_attempt_id": Path(r["handle"]["workspace"]).name}
            for r in rows if (r.get("snapshot") or {}).get("primary_state") == "ARTIFACT_SUCCESS"]
    if done:
        update_cohort_artifact_dirs(output_dir=Path(workdir), launch_id=cohort["launch_id"],
                                    completed_snapshots=done)
