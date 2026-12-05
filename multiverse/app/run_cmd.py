"""The new ``multiverse run`` for v2 manifests (APP-LAYER-REDESIGN R4, first switch).

Same ``--output`` semantics as the legacy command (state under
``<output>/.mvd-state``, bundles in ``<output>``), but planned by
PlanService and executed through RunService over an in-process kernel.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..catalog import CatalogLog
from ..client import InProcessClient
from ..index.sqlite_index import INDEX_FILENAME, open_index
from .catalog_reader import LogCatalogReader
from .compose import build_kernel
from .manifest import convert_v1, parse
from .plan import Plan, PlannedJob, build_plan
from .sweeps import run_sweep
from .triage import triage
from .runs import RunService
from .services import legacy_registry_note


@dataclass
class RunOutcome:
    lines: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    exit_code: int = 0
    snapshots: List[dict] = field(default_factory=list)


def is_v2(text: str) -> bool:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    return isinstance(data, dict) and data.get("schema_version") == 2


def is_mapping(text: str) -> bool:
    try:
        return isinstance(yaml.safe_load(text), dict)
    except yaml.YAMLError:
        return False


def plan_text(text: Optional[str], *, catalog_root: Path, backend: Optional[str],
              seed: Optional[int]) -> tuple:
    """(plan | None, notes, errors) for a v1 or v2 manifest, or — with no
    manifest — every compatible dataset × model in the catalog."""
    notes = legacy_registry_note(catalog_root)
    if text is None:
        from .preflight import all_compatible_manifest

        data = all_compatible_manifest(CatalogLog(catalog_root))
        notes.append(f"no manifest: planning all {len(data['jobs'])} compatible dataset x model pair(s)")
        if not data["jobs"]:
            return None, notes, ["catalog has no compatible dataset x model pairs"]
        text = ""
    else:
        try:
            data = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            return None, notes, [f"manifest: YAML syntax error: {exc} (yaml_syntax)"]
        if not isinstance(data, dict):
            return None, notes, ["manifest: top level must be a mapping (invalid)"]
    if data.get("schema_version") != 2:
        data, conv = convert_v1(data)
        notes += [f"v1 manifest converted in memory: {n}" for n in conv]
    if seed is not None:
        data = {**data, "global_seed": seed}
    parsed = parse(data, source_text=text)
    if not parsed.ok:
        return None, notes, [f"{e.field}: {e.message} ({e.code})" for e in parsed.errors]
    plan = build_plan(parsed.manifest, LogCatalogReader(CatalogLog(catalog_root)),
                      backend_override=backend, source_digest=parsed.source_digest)
    return plan, notes, [f"{e.field}: {e.message} ({e.code})" for e in plan.errors]


def as_simple_profile(plan: Plan, *, validators: Optional[str] = None) -> Plan:
    """``--simple``: the same kernel path, bundles at ``<output>/<job-name>/``
    (the simple-mode layout) and the requested validator level."""
    return replace(plan, jobs=tuple(
        replace(j, validators=validators or j.validators, bundle_name=j.name) for j in plan.jobs))


def unsupported(plan: Plan, *, flags: Dict[str, bool]) -> List[str]:
    out = [f"--{k.replace('_', '-')} is not supported for v2 manifests yet" for k, v in flags.items() if v]
    if plan.backend == "slurm":
        out.append("backend slurm: Slurm runs go through frozen jobs — "
                   "`multiverse hpc submit MANIFEST --workdir DIR --scheduler slurm`")
    return out


def execute(plan: Plan, *, output: Path, strict: bool, skip_completed: bool,
            manifest_text: str, engine=None, failed_only: bool = False) -> RunOutcome:
    output = Path(output).expanduser().resolve()
    state_root = output / ".mvd-state"
    state_root.mkdir(parents=True, exist_ok=True)
    runs = replace(plan, jobs=tuple(j for j in plan.jobs if not j.sweep))
    result = _execute_runs(runs, output=output, state_root=state_root, strict=strict,
                           skip_completed=skip_completed, manifest_text=manifest_text,
                           engine=engine, failed_only=failed_only) if runs.jobs else RunOutcome()
    trials: List[PlannedJob] = []
    for job in (j for j in plan.jobs if j.sweep):
        def run_one(trial: PlannedJob) -> dict:
            sub = replace(plan, jobs=(trial,))
            out = _execute_runs(sub, output=output, state_root=state_root, strict=strict,
                                skip_completed=False, manifest_text=manifest_text, engine=engine)
            result.lines.extend(out.lines)
            result.snapshots.extend(out.snapshots)
            trials.append(trial)  # trials are cohort members: each is an identified job
            return out.snapshots[0]
        try:
            best = run_sweep(job, plan, run_one=run_one, state_root=state_root)
        except ValueError as exc:  # optuna: no trial completed
            result.lines.append(f"[!!] sweep {job.name} failed: {exc}")
            result.exit_code = 1
            continue
        result.lines.append(f"[sweep] {job.name}: best {best['best_value']} {best['best_params']}")
    cohort = replace(plan, jobs=runs.jobs + tuple(trials))
    plain = [s for s in result.snapshots
             if (s.get("options") or {}).get("spec01_job_id") in {j.job_id for j in cohort.jobs}]
    if plain:
        from .evaluation import record_launch

        launch = record_launch(cohort, output=output, manifest_text=manifest_text, snapshots=plain)
        if launch:
            result.lines.append(f"launch {launch} recorded — evaluate with "
                                f"`multiverse eval --output {output}`, then `multiverse report`")
    return result


def _execute_runs(plan: Plan, *, output: Path, state_root: Path, strict: bool,
                  skip_completed: bool, manifest_text: str, engine=None,
                  failed_only: bool = False) -> RunOutcome:
    """One kernel per call (a sweep calls this per trial, like the legacy runner)."""
    kernel = build_kernel(backend=plan.backend, state_root=state_root, artifact_root=output,
                          accept_degraded=not strict, engine=engine)
    kernel.replay_from_journal()
    svc = RunService(InProcessClient(kernel=kernel), state_root)
    result = RunOutcome()

    async def go() -> None:
        if skip_completed:
            rerun = svc.hidden_reruns(plan)
            if rerun:  # an absence is always visible (ADR 0004 Q4)
                result.lines.append(f"{rerun} job(s) rerun despite a hidden successful result")
        attempts = await svc.submit_plan(plan, strict=strict, manifest_text=manifest_text,
                                         skip_completed=skip_completed, failed_only=failed_only)
        skipped = len(plan.jobs) - len(attempts)
        if skipped:
            what = "not-failed" if failed_only else "completed"
            result.lines.append(f"skipped {skipped} {what} job(s)")
        for a in attempts:
            await kernel._execution_tasks[a]  # noqa: SLF001
        with open_index(state_root / INDEX_FILENAME) as idx:
            for a in attempts:
                snap = await kernel.query_run(physical_attempt_id=a)
                idx.upsert_run(snap)
                result.snapshots.append(snap)
                ok = snap["primary_state"] == "ARTIFACT_SUCCESS"
                result.exit_code |= 0 if ok else 1
                result.lines.append(
                    f"[{'OK' if ok else '!!'}] {a} {snap['primary_state']} "
                    f"{snap.get('artifact_dir') or snap.get('failure_reason') or ''}")
                t = triage(snap)
                if t is not None:
                    result.lines.append("     " + t.render().replace("\n", "\n     "))
        await kernel.shutdown()

    asyncio.run(go())
    return result

